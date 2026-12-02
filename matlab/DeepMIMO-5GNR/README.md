# DeepMIMO-5GNR: A Generic Deep Learning Dataset for Millimeter Wave and Massive MIMO Applications

## Changes in this copy

This copy modifies the upstream DeepMIMO-5GNR package (CC BY-NC-SA 4.0) as follows.

- `DeepMIMO_Dataset_Generator.m` is omitted; `../genchannel.m` calls `read_params` and `DeepMIMO_generator` directly.
- `parameters.m` is set to the configuration of the paper:
  - scenario `O1_28`, active base stations 1-18 (`params.active_BS = 1:18`);
  - user rows 1 to 5203 (`params.active_user_last = 5203`), with `params.row_subsampling = 0.4` and `params.user_subsampling = 0.4`;
  - new parameter `params.ue_rcs = [-20, 0]`, the range from which the radar cross-section of each UE is sampled uniformly;
  - `params.saveDataset = 1`, moved up to the main parameter block;
  - the parameters that are overridden by the 5G-toolbox settings are grouped in a separate block, and a comment typo is corrected.
- `DeepMIMO_functions/DeepMIMO_generator.m`: the per-user channel construction and the BS-to-BS channel construction (`construct_DeepMIMO_channel_5G` calls) are commented out. `../genchannel.m` and `../e2esim.m` build the channels from the stored ray-tracing path parameters.

This is a MATLAB code package of the DeepMIMO dataset generated using [Remcom Wireless InSite](http://www.remcom.com/wireless-insite) software. The [DeepMIMO dataset](https://deepmimo.net/) is a publicly available parameterized dataset published for deep learning applications in mmWave and massive MIMO systems.
This code uses MATLAB 5G Toolbox. The ray-tracing results are utilized with [the custom CDL channel of MATLAB 5G Toolbox](https://www.mathworks.com/help/5g/ref/nrcdlchannel-system-object.html) to generate the channels.


This MATLAB code package is related to the following article: 
>Ahmed Alkhateeb, “[DeepMIMO: A Generic Deep Learning Dataset for Millimeter Wave and Massive MIMO Applications](https://arxiv.org/pdf/1902.06435.pdf),” in Proc. of Information Theory and Applications Workshop (ITA), San Diego, CA, Feb. 2019.
# Abstract of the Article
Machine learning tools are finding interesting applications in millimeter wave (mmWave) and massive MIMO systems. This is mainly thanks to their powerful capabilities in learning unknown models and tackling hard optimization problems. To advance the machine learning research in mmWave/massive MIMO, however, there is a need for a common dataset. This dataset can be used to evaluate the developed algorithms, reproduce the results, set *benchmarks*, and compare the different solutions. In this work, we introduce the DeepMIMO dataset, which is a generic dataset for mmWave/massive MIMO channels. The DeepMIMO dataset generation framework has two important features. First, the DeepMIMO channels are constructed based on accurate ray-tracing data obtained from Remcom Wireless InSite. The DeepMIMO channels, therefore, capture the dependence on the environment geometry/materials and transmitter/receiver locations, which is essential for several machine learning applications. Second, the DeepMIMO dataset is generic/parameterized as the researcher can adjust a set of system and channel parameters to tailor the generated DeepMIMO dataset for the target machine learning application. The DeepMIMO dataset can then be completely defined by the (i) the adopted ray-tracing scenario and (ii) the set of parameters, which enables the accurate definition and reproduction of the dataset. In this paper, an example DeepMIMO dataset is described based on an outdoor ray-tracing scenario of 18 base stations and more than one million users. The paper also shows how this dataset can be used in an example deep learning application of mmWave beam prediction.

# Installation & Dataset Generation
**To generate the dataset, please refer to [this website](https://deepmimo.net/versions/5gnr/) for the different dataset options and their generation steps.

If you have any questions regarding the code and used dataset, please contact [Ahmed Alkhateeb](https://www.aalkhateeb.net/).

# License and Referencing
This code package is licensed under a [Creative Commons Attribution-NonCommercial-ShareAlike 4.0 International License](https://creativecommons.org/licenses/by-nc-sa/4.0/). If you in any way use this code for research that results in publications, please cite both the original article and the Remcom Wireless InSite website:
> - A. Alkhateeb, “[DeepMIMO: A Generic Deep Learning Dataset for Millimeter Wave and Massive MIMO Applications](https://arxiv.org/pdf/1902.06435.pdf),” in Proc. of Information Theory and Applications Workshop (ITA), San Diego, CA, Feb. 2019.
> - Remcom, Wireless insite, “http://www.remcom.com/wireless-insite”
