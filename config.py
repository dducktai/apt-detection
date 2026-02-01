"""
Configuration file for MAGNN APT Detection model
Centralized parameter management for better maintainability
"""

import torch

class Config:
    """Central configuration class for MAGNN model"""
    
    # Model Architecture
    HIDDEN_DIM = 64         # Reduced for memory efficiency
    NUM_HEADS = 4           # Reduced for memory efficiency  
    ATTN_VEC_DIM = 32        # Reduced for memory efficiency
    DROPOUT_RATE = 0.5
    RNN_TYPE = 'gru'
    OUT_DIM = 2             # Binary classification
    
    # Training Parameters
    LEARNING_RATE = 0.0005
    WEIGHT_DECAY = 0.01
    NUM_EPOCHS = 100
    PATIENCE = 10
    MAX_GRAD_NORM = 1.0
    
    # Data Processing
    BATCH_SIZE = 1024         # Reduced for better memory management
    ACCUMULATION_STEPS = 8  # Increased to maintain effective batch size
    MAX_METAPATHS = 10       # Reduced for memory constraints
    NODE_BUFFER_RATIO = 0.1 # 10% buffer instead of fixed amount
    
    # Memory Management
    MEMORY_CLEANUP_INTERVAL = 10    # Clean memory every N batches
    ENABLE_MIXED_PRECISION = False  # Set to True if supported
    
    # Prediction Settings
    PREDICTION_BATCH_SIZE = 512     # Batch size for prediction (memory optimized)
    PREDICTION_THRESHOLD = 0.9      # Confidence threshold for malicious classification
    MAX_ATTACK_PATHS_PER_NODE = 30  # Giới hạn attack paths cho mỗi node
    MAX_PATH_LENGTH = 5             # Độ dài tối đa của attack path
    MAX_NEIGHBORS = 20              # Số neighbors tối đa để explore
    MEMORY_OPTIMIZE = True          # Enable memory optimization by default
    
    # Reproducibility
    RANDOM_SEED = 42
    
    # Paths
    DEFAULT_DATA_PATH = 'data/magnn_dataset_enhanced.pkl'
    DEFAULT_METAPATH_PATH = 'data/MAGNN_format/metapath_enhanced.json'
    DEFAULT_MODEL_SAVE_PATH = 'magnn_nc_model.pt'
    DEFAULT_INPUT_PATH = 'data/predict/predict.txt'
    RESULT_DIR = 'data/predict/result'
    
    # Logging
    LOG_LEVEL = 'INFO'
    LOG_FORMAT = '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    
    # Device Configuration
    @staticmethod
    def get_device():
        """Get optimal device for training"""
        if torch.cuda.is_available():
            device = torch.device('cuda')
            # Set memory fraction if needed
            if hasattr(torch.cuda, 'set_per_process_memory_fraction'):
                torch.cuda.set_per_process_memory_fraction(0.8)  # Use 80% of GPU memory
        else:
            device = torch.device('cpu')
        return device
    
    # Validation
    @classmethod
    def validate(cls):
        """Validate configuration parameters"""
        assert cls.HIDDEN_DIM > 0, "HIDDEN_DIM must be positive"
        assert cls.NUM_HEADS > 0, "NUM_HEADS must be positive"
        assert cls.ATTN_VEC_DIM > 0, "ATTN_VEC_DIM must be positive"
        assert 0 <= cls.DROPOUT_RATE <= 1, "DROPOUT_RATE must be between 0 and 1"
        assert cls.LEARNING_RATE > 0, "LEARNING_RATE must be positive"
        assert cls.BATCH_SIZE > 0, "BATCH_SIZE must be positive"
        assert cls.ACCUMULATION_STEPS > 0, "ACCUMULATION_STEPS must be positive"
        assert cls.MAX_METAPATHS > 0, "MAX_METAPATHS must be positive"
        assert 0 < cls.NODE_BUFFER_RATIO <= 1, "NODE_BUFFER_RATIO must be between 0 and 1"
        
        # Prediction validation
        assert cls.PREDICTION_BATCH_SIZE > 0, "PREDICTION_BATCH_SIZE must be positive"
        assert 0 <= cls.PREDICTION_THRESHOLD <= 1, "PREDICTION_THRESHOLD must be between 0 and 1"
        assert cls.MAX_ATTACK_PATHS_PER_NODE > 0, "MAX_ATTACK_PATHS_PER_NODE must be positive"
        assert cls.MAX_PATH_LENGTH > 0, "MAX_PATH_LENGTH must be positive"
        assert cls.MAX_NEIGHBORS > 0, "MAX_NEIGHBORS must be positive"
        
        # Effective batch size check
        effective_batch_size = cls.BATCH_SIZE * cls.ACCUMULATION_STEPS
        if effective_batch_size < 64:
            print(f"Warning: Effective batch size ({effective_batch_size}) is quite small")
        
        return True

# Export the default configuration
DEFAULT_CONFIG = Config 