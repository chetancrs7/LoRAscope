# Architecture

LoRAscope will load the released weights of a brain foundation model into a TensorFlow
encoder, attach LoRA adapters to its attention layers, train them on public recordings, and
compare the network's internal representations before and after adaptation. Each stage has
its own package under `src/lorascope/`, and the PyTorch reference is used only to check that
the TensorFlow port matches it. None of this is implemented yet.

## TODO

- [ ] Encoder: module structure, weight-name mapping and parity criteria (Phase 3)
- [ ] Data: recording format, preprocessing order and windowing (Phase 4)
- [ ] LoRA: layer design and target modules (Phase 5)
- [ ] Training: loop, experiment tracking and where adapters are saved (Phase 6)
- [ ] Probes: which layers are compared, and how (Phase 7)
- [ ] API: endpoints and response schemas (Phase 8)
- [ ] Serving: export format and container layout (Phase 9)
- [ ] Diagram of how data moves between the packages
