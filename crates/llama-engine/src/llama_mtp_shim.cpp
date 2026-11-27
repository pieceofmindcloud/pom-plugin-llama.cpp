// Pontes C para as entradas NextN/MTP do llama.cpp.
//
// Mantemos uma FFI estável para o Rust sem depender da saída do bindgen nem
// de `#[link_name]` específico de ABI.
//
// No fork atual, estas funções são declaradas em `include/llama.h` dentro de
// `extern "C"`. Portanto, as chamadas abaixo também precisam de linkage C:
// declará-las como C++ (como fazíamos quando viviam em `llama-ext.h`) gera
// referências mangled que não existem na biblioteca. Os protótipos ficam
// locais para não expor os diretórios de include do llama.cpp ao `cc`.

#include <stdint.h>

struct llama_context;

extern "C" {
void    llama_set_embeddings_nextn  (llama_context * ctx, bool value, bool masked);
void    llama_set_nextn_layer_offset(llama_context * ctx, int32_t offset);
float * llama_get_embeddings_nextn  (llama_context * ctx);
float * llama_get_embeddings_nextn_ith(llama_context * ctx, int32_t i);
}

extern "C" {

void pom_llama_set_embeddings_nextn(llama_context * ctx, bool value, bool masked) {
    llama_set_embeddings_nextn(ctx, value, masked);
}

void pom_llama_set_nextn_layer_offset(llama_context * ctx, int32_t offset) {
    llama_set_nextn_layer_offset(ctx, offset);
}

float * pom_llama_get_embeddings_nextn(llama_context * ctx) {
    return llama_get_embeddings_nextn(ctx);
}

float * pom_llama_get_embeddings_nextn_ith(llama_context * ctx, int32_t i) {
    return llama_get_embeddings_nextn_ith(ctx, i);
}

} // extern "C"
