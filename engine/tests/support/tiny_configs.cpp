#include "support/tiny_configs.hpp"

namespace sydrix::test {

using format::SdxDtype;

// What the tests of the forward pass use: the sizes of k_quant_config() in test_forward.cpp.
TinyConfig wide_tiny() {
  TinyConfig c;
  c.hidden = 256;
  c.n_heads = 4;
  c.n_kv_heads = 2;
  c.head_dim = 64;
  c.intermediate = 512;
  c.rotary_dim = 64;
  return c;
}

// Kimi delta attention, gated latent attention and ordinary attention in turn, with a mixture of
// experts of which one is shared.
TinyConfig hybrid_tiny() {
  TinyConfig c = wide_tiny();
  c.matrix_dtype = SdxDtype::kQ4K;
  c.mixers = {"kda", "gated_mla", "gqa"};
  c.n_layers = 4;
  c.n_experts = 16;
  c.top_k = 4;
  c.expert_groups = 4;
  c.n_shared = 1;
  c.intermediate = 256;
  c.context_length = 1024;
  return c;
}

// Two kinds of recurrent mixers and attention with an output gate, with FFNs that have no gate.
TinyConfig gated_tiny() {
  TinyConfig c = wide_tiny();
  c.matrix_dtype = SdxDtype::kQ5K;
  c.mixers = {"gated_delta_net", "mamba2", "gqa"};
  c.n_layers = 3;
  c.output_gate = true;
  c.ffn_gate = false;
  c.context_length = 1024;
  return c;
}

// Mixtures that route by softmax, without groups.
TinyConfig softmax_moe_tiny() {
  TinyConfig c;
  c.n_experts = 8;
  c.top_k = 2;
  return c;
}

// Layers with a mixer only, with an FFN only, and with both.
TinyConfig partial_tiny() {
  TinyConfig c = hybrid_tiny();
  c.n_layers = 5;
  c.layer_parts = {"mixer", "ffn", "mixer", "mixer", "both"};
  return c;
}

std::vector<std::pair<std::string, TinyConfig>> tiny_configs() {
  std::vector<std::pair<std::string, TinyConfig>> out;
  out.emplace_back("tiny gqa and dense", TinyConfig{});
  TinyConfig kda;
  kda.mixers = {"kda"};
  out.emplace_back("tiny kda", kda);
  TinyConfig mla16 = wide_tiny();
  mla16.mixers = {"gated_mla"};
  mla16.n_heads = 16;
  mla16.context_length = 4096;
  out.emplace_back("tiny gated_mla, 16 heads", mla16);
  TinyConfig mla4 = mla16;
  mla4.n_heads = 4;
  out.emplace_back("tiny gated_mla, 4 heads", mla4);
  TinyConfig window = wide_tiny();
  window.n_layers = 3;
  window.window = 16;
  window.rope = "neox";
  out.emplace_back("tiny swa, yarn", window);
  out.emplace_back("tiny hybrid with experts", hybrid_tiny());
  out.emplace_back("tiny gated mixers, dense", gated_tiny());
  out.emplace_back("tiny softmax experts", softmax_moe_tiny());
  out.emplace_back("tiny layers with one Block", partial_tiny());
  return out;
}

}  // namespace sydrix::test
