# AGENTS.md - pom-plugin-llama.cpp

Motor llama.cpp do POM. Código movido de `crates/llama-engine` do `pom-jair`;
o mapa de módulos e as notas de implementação estão em `crates/llama-engine/AGENTS.md`.

- Este crate é carregado **no processo** do POM (crate Rust, não plugin
  `cdylib`). Não introduza IPC no caminho quente da inferência.
- Não há `brand` aqui: o prefixo GGUF é `crate::GGUF_PREFIX`. Ao mudar, mude o
  `slug` do `brand.json` do POM também.
- O fork do llama.cpp não é modificado por este repositório.
- Push direto em `main`, conforme o AGENTS.md do workspace.
- **It must build on ARM too (aarch64: Linux ARM servers, Apple Silicon, Jetson).**
  C's `char` is signed on x86_64 and **unsigned** on aarch64 Linux, so the
  binding's `c_char` is `i8` on one and `u8` on the other. Never write
  `as *mut i8` / `as *const i8` for a C string or buffer: use
  `std::ffi::c_char` (`as *const c_char`) or `.cast()`, which follow the
  platform. A hardcoded `i8` compiles on x86_64 and breaks the ARM build
  (fixed by an outside contribution, pull request #1, 2026-12). Check with
  `cargo check --target aarch64-unknown-linux-gnu` when touching FFI calls.
