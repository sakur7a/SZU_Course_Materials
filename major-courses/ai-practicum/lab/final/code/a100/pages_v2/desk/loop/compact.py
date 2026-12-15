def restore_state(model, src):
    import numpy as np
    import paddle
    full = model.state_dict()
    with np.load(src, allow_pickle=False) as data:
        assert set(data.files) == {k for k in full if not k.startswith(("head.gtc_head.", "head.before_gtc."))}
        for k in data.files:
            a = data[k]
            if a.dtype == np.float16:
                a = a.astype(np.float32)
            assert tuple(full[k].shape) == a.shape
            full[k] = paddle.to_tensor(a)
    model.set_state_dict(full)

