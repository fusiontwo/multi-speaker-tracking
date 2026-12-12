"""Backport the upstream Gemma3n KV donor path into the isolated 4.55 run."""
from types import MethodType

def install(text_model):
    """Use per-forward KV from the last non-sharing layer of each attention type.

    Preserve autograd connections to both donors during checkpoint recomputation.
    A single invocation of the training driver owns each model instance.
    """
    import transformers
    from transformers.models.gemma3n import modeling_gemma3n as mg
    assert transformers.__version__=='4.55.0'
    layers=[layer.self_attn for layer in text_model.layers]
    donors={a.kv_shared_layer_index for a in layers if a.is_kv_shared_layer}
    assert donors and all(not layers[index].is_kv_shared_layer for index in donors)
    if getattr(text_model,'_phasecoder_forward_kv',None) is not None:
        raise ValueError('KV sharing already installed')
    bank={}
    text_model._phasecoder_forward_kv=bank
    text_model.register_forward_pre_hook(lambda module,args: bank.clear())

    def forward(self,hidden_states,position_embeddings,attention_mask,past_key_value=None,cache_position=None,**kwargs):
        shape=(*hidden_states.shape[:-1],-1,self.config.head_dim)
        cos,sin=position_embeddings
        def rotary(t):
            return mg.apply_rotary_pos_emb(t,cos,sin,unsqueeze_dim=2).transpose(1,2)
        q=rotary(self.q_norm(self.q_proj(hidden_states).view(shape)))
        if self.is_kv_shared_layer:
            k,v=bank[self.kv_shared_layer_index]
        else:
            k=rotary(self.k_norm(self.k_proj(hidden_states).view(shape)))
            v=self.v_norm(self.v_proj(hidden_states).view(shape)).transpose(1,2)
            if past_key_value is not None:
                k,v=past_key_value.update(k,v,self.layer_idx,dict(sin=sin,cos=cos,cache_position=cache_position,
                                                                sliding_window=self.sliding_window))
            bank[self.layer_idx]=(k,v)
        backend=self.config._attn_implementation
        fn=mg.eager_attention_forward if backend=='eager' else mg.ALL_ATTENTION_FUNCTIONS[backend]
        out,weights=fn(self,q,k,v,attention_mask,dropout=self.attention_dropout if self.training else 0.,
                       scaling=1.,sliding_window=self.sliding_window,**kwargs)
        return self.o_proj(out.reshape(*hidden_states.shape[:-1],-1).contiguous()),weights

    for a in layers:
        if a.is_kv_shared_layer or a.layer_idx in donors:
            a.forward=MethodType(forward,a)
    return bank
