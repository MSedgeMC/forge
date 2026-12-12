{
  description = "Forge: drop-in Rust compiler backend & shared build cache (zero LLVM)";

  inputs = {
    nixpkgs.url = "github:NixOS/nixpkgs/nixpkgs-unstable";
    rust-overlay = {
      url = "github:oxalica/rust-overlay";
      inputs.nixpkgs.follows = "nixpkgs";
    };
  };

  outputs = { self, nixpkgs, rust-overlay }:
    let
      systems = [
        "x86_64-linux"
        "aarch64-linux"
        "aarch64-darwin"
      ];

      toolchainToml = nixpkgs.lib.importTOML ./rust-toolchain.toml;

      forAllSystems = f:
        nixpkgs.lib.genAttrs systems (system:
          let
            pkgs = import nixpkgs {
              inherit system;
              overlays = [ rust-overlay.overlays.default ];
            };
            toolchain = pkgs.rust-bin.fromRustupToolchainFile ./rust-toolchain.toml;
            devToolchain = toolchain.override {
              extensions = toolchainToml.toolchain.components ++ [
                "clippy"
                "rust-analyzer"
                "rustfmt"
              ];
              targets = [
                "wasm32-wasip1"
                "wasm32-wasip1-threads"
                "wasm32-unknown-unknown"
              ];
            };
          in
          f { inherit pkgs system toolchain devToolchain; });

      mkForge = { pkgs, toolchain, wrapToolchain ? true }:
        let
          inherit (pkgs) lib stdenv;
          cargoToml = lib.importTOML ./Cargo.toml;
          pluginExt = if stdenv.hostPlatform.isDarwin then "dylib" else "so";
          pluginName = "librustc_codegen_forge.${pluginExt}";
          rustPlatform = pkgs.makeRustPlatform {
            cargo = toolchain;
            rustc = toolchain;
          };

          unwrapped = rustPlatform.buildRustPackage {
            pname = "forge";
            version = cargoToml.workspace.package.version;

            src = lib.fileset.toSource {
              root = ./.;
              fileset = lib.fileset.unions [
                ./Cargo.toml
                ./Cargo.lock
                ./rust-toolchain.toml
                ./crates
                ./keys
                ./tests
              ];
            };

            cargoLock.lockFile = ./Cargo.lock;

            # The backend links against the unwrapped toolchain sysroot.
            auditable = false;
            doCheck = false;

            cargoBuildFlags = [
              "-p"
              "forge-tool"
              "-p"
              "rustc_codegen_forge"
            ];

            # `forge-tool` embeds `rust-toolchain.toml` and optional `FORGE_BUILD_*` metadata.
            FORGE_BUILD_CHANNEL = "nix";
            FORGE_BUILD_SHA = self.shortRev or self.dirtyShortRev or "";

            postInstall = ''
              mkdir -p "$out/backend"
              plugin=$(find target -path '*/release/${pluginName}' -type f | head -n 1)
              if [ -z "$plugin" ]; then
                echo "error: failed to locate built ${pluginName}" >&2
                exit 1
              fi
              install -m 644 "$plugin" "$out/backend/${pluginName}"
              {
                "${toolchain}/bin/rustc" -vV
                printf 'toolchain: %s\n' "${toolchainToml.toolchain.channel}"
              } > "$out/backend/librustc_codegen_forge.rustc-version"
              rm -rf "$out/lib"
            '';

            # `patchELF` shrinks `RUNPATH`, which can strip the plugin's link path to
            # `librustc_driver-<hash>.so` in the toolchain sysroot.
            dontPatchELF = stdenv.hostPlatform.isLinux;

            meta = with lib; {
              description = "Drop-in Rust compiler backend & shared build cache (zero LLVM)";
              homepage = "https://forge.prismsdk.dev/";
              license = with licenses; [ mit asl20 ];
              platforms = systems;
              mainProgram = "forge";
            };
          };
        in
        if !wrapToolchain then
          unwrapped
        else
          pkgs.symlinkJoin {
            name = "forge-${unwrapped.version}";
            paths = [ unwrapped ];
            nativeBuildInputs = [ pkgs.makeWrapper ];
            postBuild = ''
              rm "$out/bin/forge"
              makeWrapper "${unwrapped}/bin/forge" "$out/bin/forge" \
                --set-default FORGE_CARGO "${toolchain}/bin/cargo" \
                --set-default FORGE_RUSTC "${toolchain}/bin/rustc" \
                --set-default FORGE_BACKEND "${unwrapped}/backend/${pluginName}" \
                --suffix PATH : "${lib.makeBinPath [ toolchain stdenv.cc ]}"
            '';
            meta = unwrapped.meta;
          };
    in
    {
      overlays.default = final: prev:
        let
          ro = prev.lib.fix (ro: rust-overlay.overlays.default (final // ro) prev);
          toolchain = ro.rust-bin.fromRustupToolchainFile ./rust-toolchain.toml;
        in
        {
          forge = mkForge { pkgs = final; inherit toolchain; };
          forge-unwrapped = mkForge { pkgs = final; inherit toolchain; wrapToolchain = false; };
        };

      packages = forAllSystems ({ pkgs, toolchain, ... }:
        let
          forge = mkForge { inherit pkgs toolchain; };
          forge-unwrapped = mkForge { inherit pkgs toolchain; wrapToolchain = false; };
        in
        {
          default = forge;
          inherit forge forge-unwrapped;
        });

      apps = forAllSystems ({ system, ... }: {
        default = {
          type = "app";
          program = "${self.packages.${system}.default}/bin/forge";
          meta = self.packages.${system}.default.meta;
        };
      });

      checks = forAllSystems ({ pkgs, system, ... }:
        let
          target = pkgs.stdenv.hostPlatform.rust.rustcTargetSpec;
        in
        {
          workspace = self.packages.${system}.forge-unwrapped.overrideAttrs (_: {
            doCheck = true;
            checkPhase = ''
              runHook preCheck
              export HOME=$(mktemp -d)
              # Non-x86_64 Nix sandboxes only provide a native C toolchain, not an x86-64 cross-assembler.
              cargo test --workspace --exclude forge-tool --locked --offline --release --target ${target}${pkgs.lib.optionalString (!pkgs.stdenv.hostPlatform.isx86_64) " -- --skip=asm::x86::tests::bun_highway_brotli_lengths_wrapper_and_assembly"}

              # The CLI integration tests assume that cargo and rustc share a bin directory.
              # The Linux sandbox also maps the owner of / to uid 65534.
              cargo test -p forge-tool --bin forge --locked --offline --release --target ${target} -- \
                ${pkgs.lib.optionalString pkgs.stdenv.hostPlatform.isLinux ''
                  --skip=front::tests::plugins_other_users_could_replace_are_untrusted \
                  --skip=front::tests::standard_directories_are_trusted
                ''}

              # The Nix build must refuse to install a second copy, even with --force.
              forge=target/${target}/release/forge
              export FORGE_HOME="$(mktemp -d)/.forge"
              if "$forge" self-update --force > self-update.log 2>&1; then
                cat self-update.log
                exit 1
              fi
              cat self-update.log
              grep -F 'managed by Nix' self-update.log
              test ! -e "$FORGE_HOME"
              runHook postCheck
            '';
          });
        });

      devShells = forAllSystems ({ pkgs, devToolchain, ... }: {
        default = pkgs.mkShell {
          name = "forge-dev";
          packages = [
            devToolchain
            pkgs.nodejs_22
            pkgs.python3
            pkgs.python3Packages.pyyaml
            pkgs.shellcheck
          ];

          env = {
            RUST_SRC_PATH = "${devToolchain}/lib/rustlib/src/rust/library";
            CARGO_INCREMENTAL = "0";
          };
        };
      });
    };
}
