def static_runner(folder):
    import paddle.inference as infer
    import numpy as np
    graph=folder/'inference.json'
    if not graph.is_file():graph=folder/'inference.pdmodel'
    cfg=infer.Config(str(graph),str(folder/'inference.pdiparams'))
    cfg.disable_gpu()
    cfg.set_cpu_math_library_num_threads(2)
    cfg.enable_mkldnn()
    cfg.set_mkldnn_cache_capacity(12)
    cfg.disable_glog_info()
    engine=infer.create_predictor(cfg)
    assert len(engine.get_input_names())==1
    inp=engine.get_input_handle(engine.get_input_names()[0])
    out=engine.get_output_handle(engine.get_output_names()[0])
    def forward(items):
        x=np.ascontiguousarray(items,dtype='float32')
        inp.reshape(list(x.shape))
        inp.copy_from_cpu(x)
        engine.run()
        return out.copy_to_cpu()
    return forward

