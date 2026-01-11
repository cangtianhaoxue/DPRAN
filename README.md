DPRAN-EEG: Dual-Pathway Regulated Attention Network for EEG-Based Identification

 **Introduction** 
This project implements an EEG-based identity recognition model (DPRAN-DeepResidual) using a dual-pathway regulated attention network. It strictly adheres to the original document design and supports feature extraction and identity classification for multi-band, multi-channel EEG signals.

 **Key Features** 
- Strictly follows the document-designed dual-pathway attention mechanism 
- Supports five-band EEG power feature input 
- Includes a Top-Down pathway with identity features 
- Implements quality-aware fusion gating based on band stability 
- Supports multiple extension variants (residual, deep, lite versions)


 **Model Architecture** 
- Input Module (EEGInputModule): Channel position encoding + Band identifier encoding
- Bottom-Up Pathway (BottomUpPath): Band-adaptive attention
- Top-Down Pathway (TopDownPath): Identity feature embedding + Band preference inference
- Fusion Gate (FusionGate): Quality-aware adaptive fusion
- Output Module (OutputModule): Individual identity classification


torch>=1.9.0
numpy>=1.21.0
scipy>=1.7.0
scikit-learn>=0.24.0
matplotlib>=3.3.0
tqdm>=4.62.0