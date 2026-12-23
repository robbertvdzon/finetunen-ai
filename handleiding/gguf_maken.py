# Deze omzetting is specifiek voor Qwen2.5 0,5B Instruct.
import gguf

def schrijf_gguf(model, naam):
    w = gguf.GGUFWriter(naam + ".gguf", "qwen2")
    w.add_name(naam)
    w.add_file_type(1)
    w.add_block_count(24)
    w.add_context_length(32768)
    w.add_embedding_length(896)
    w.add_feed_forward_length(4864)
    w.add_head_count(14)
    w.add_head_count_kv(2)
    w.add_rope_freq_base(1000000.0)
    w.add_layer_norm_rms_eps(1e-6)
    w.add_tokenizer_model("gpt2")
    w.add_tokenizer_pre("qwen2")
    t = json.loads(Path("qwen/tokenizer.json").read_text())
    woorden = [f"[PAD{i}]" for i in range(151936)]
    types = [5] * len(woorden)
    for woord, i in t["model"]["vocab"].items():
        woorden[i], types[i] = woord, 1
    for extra in t["added_tokens"]:
        i = extra["id"]
        woorden[i], types[i] = extra["content"], 3 if extra["content"].startswith("<|") else 4
    w.add_token_list(woorden)
    w.add_token_types(types)
    w.add_token_merges(t["model"]["merges"])
    w.add_eos_token_id(151645)
    w.add_bos_token_id(151643)
    w.add_pad_token_id(151643)
    w.add_add_bos_token(False)
    w.add_add_eos_token(False)
    w.add_chat_template(tok.chat_template)
    namen = gguf.get_tensor_name_map(gguf.MODEL_ARCH.QWEN2, 24)
    for k, x in tree_flatten(model.parameters()):
        doel = namen.get_name(k, try_suffixes=(".weight", ".bias"))
        assert doel, k
        dtype = mx.float16 if x.ndim == 2 else mx.float32
        w.add_tensor(doel, np.array(x.astype(dtype)))
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
