# Third-party notices

MedPFN's original wrapper, table handling, sampler, CLI, tests and documentation
are distributed under the MIT license in `LICENSE`.

## TabPFN

The optional `tabpfn` extra depends on the official `tabpfn==9.2.0` package and explicitly
selects **TabPFN v2.5** through `ModelVersion.V2_5`. The TabPFN Python package
version and the model version are different identifiers.

TabPFN 9.2.0 source code is licensed under Apache-2.0. Its model weights have
separate licenses. TabPFN v2.5 weights and their outputs are governed by the
**TABPFN-2.5 License v1.1**, which restricts their use to the purposes permitted by
that license. MedPFN's MIT license does not replace those terms or grant rights
to the model weights or outputs.

- [TabPFN repository and code license](https://github.com/PriorLabs/TabPFN/tree/v9.2.0)
- [Official v2.5 model card](https://huggingface.co/Prior-Labs/tabpfn_2_5)
- [TABPFN-2.5 License v1.1](https://huggingface.co/Prior-Labs/tabpfn_2_5/blob/main/LICENSE)
- [Official model licensing guidance](https://docs.priorlabs.ai/models#tabpfn-model-license)

No TabPFN source files or model weights are vendored in this repository. The
adapter calls the upstream differentiable input API and does not patch installed
packages. Other dependencies retain their respective licenses.

## TabICL

The optional `tabicl` extra depends on `tabicl==2.2.1`, whose code is licensed
under BSD-3-Clause. Its checkpoints are downloaded by the upstream loader from
the [TabICL Hugging Face repository](https://huggingface.co/jingang/TabICL),
whose model card declares BSD-3-Clause. No TabICL source or weights are vendored here.
