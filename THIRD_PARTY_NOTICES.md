# Third-party notices

## Software

Haotian Shen licenses BlinkMimic2-HOI under the MIT License. Portions of the CLI, motion processing and deployment code derived from DexWeave retain the MIT notice `Copyright (c) 2026 DexWeave Authors`. [MIT license text](LICENSE)

The training backend in `backends/blinkmimic/` adapts Jiayu Li’s MIT-licensed *BlinkMimic 2* at revision `c6a3f27a78e8e068a597aa44548e9a5c5d44a16d`. It includes contributions from BlinkMimic (Fuyi Chen), InstantTrack (Huy-Quang Dao) and supermimic_vibed (Chong Zhang, ETH Zurich). [BlinkMimic 2 source](https://github.com/jyl681/blinkmimic2/tree/c6a3f27a78e8e068a597aa44548e9a5c5d44a16d) · [BlinkMimic 2 license](backends/blinkmimic/LICENSE) · [Upstream MIT notices](backends/blinkmimic/THIRD_PARTY_NOTICES.md)

MuJoCo, MuJoCo-Warp, NVIDIA Warp and mjlab use Apache-2.0. PyTorch uses BSD-3-Clause, and ONNX Runtime uses MIT. Their distributions include notices for bundled third-party components.

## Reference data, geometry, derived policies and recordings

The software licenses cover source code. The underlying dataset and model terms continue to apply to reference motions, meshes and materials derived from them. Credit the original dataset and DexWeave when using the corresponding retargeted examples. [DexWeave dataset card](https://huggingface.co/datasets/naichuan04/DexWeave)

| Source | Materials and terms |
|---|---|
| HUMOTO, Adobe Research | Basket lift and transfer, trash can, shelf vase, walking bowl and shaking bowl. The Adobe Research License v1.1 permits use, modification, display and redistribution for noncommercial academic research and teaching. Include the license and retain notices on redistribution. [License copy](licenses/HUMOTO-Adobe-Research-v1.1.pdf) · [HUMOTO project](https://adobe-research.github.io/humoto/) |
| OMOMO, Jiaman Li et al. | Suitcase motion and object geometry from *Object Motion Guided Human Motion Synthesis*. The MIT license covers the implementation. The dataset and mesh providers govern redistribution of their materials. The published data README contains no explicit redistribution grant. [Project](https://lijiaman.github.io/projects/omomo/) · [Dataset distribution](https://github.com/lijiaman/omomo_release) |
| GRAB, Max Planck Institute for Intelligent Systems | Subject s8, stamp. GRAB licenses the data and software to individual users for noncommercial scientific research, education and artistic projects. Its standard agreement prohibits sharing or redistributing the licensed materials. ContactDB is the source of applicable household-object models used by GRAB. [GRAB agreement](https://grab.is.tue.mpg.de/license.html) · [GRAB project](https://grab.is.tue.mpg.de/) · [ContactDB](https://contactdb.cc.gatech.edu/) |
| Unitree G1 and Inspire hands | The robot geometry derives from Unitree’s G1 description, including the Inspire DFQ hand assembly. The Unitree ROS distribution carries the BSD 3-Clause notice. Hand geometry from other providers retains the applicable provider’s terms. The model uses six independent hand commands per side and twelve coupled finger joints in total. [Unitree license](licenses/Unitree-BSD-3-Clause.txt) · [Unitree G1 models at the source revision](https://github.com/unitreerobotics/unitree_ros/tree/d6f13aad60320ce1d60a07b82a76b5a553f2a0a9/robots/g1_description) |
| BONES-SEED, Bones Studio | Upstream BlinkMimic 2 also supports this independently licensed dataset. Access requires the BONES Motion Capture Dataset License Agreement. The eight bundled policies use HUMOTO, OMOMO and GRAB. [Bones Studio](https://bones.studio/) · [BlinkMimic 2](https://github.com/jyl681/blinkmimic2) |
