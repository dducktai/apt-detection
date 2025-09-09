"""
Validation and monitoring utilities for MAGNN model
Centralized data validation and model health monitoring
"""

import torch
import numpy as np
import logging
from typing import List, Tuple, Dict, Any, Optional
import psutil
import os

logger = logging.getLogger(__name__)

class DataValidator:
    """Validator for input data consistency and quality"""
    
    @staticmethod
    def validate_dataset(data: Dict[str, Any]) -> bool:
        """Validate loaded dataset structure and content"""
        required_keys = [
            'features_list', 'type_mask', 'edge_lists', 'labels',
            'train_idx', 'val_idx', 'test_idx', 'metapath_instances'
        ]
        
        # Check required keys
        missing_keys = [key for key in required_keys if key not in data]
        if missing_keys:
            raise ValueError(f"Missing required keys in dataset: {missing_keys}")
        
        # Validate features_list
        features_list = data['features_list']
        if not isinstance(features_list, (list, tuple)) or len(features_list) == 0:
            raise ValueError("features_list must be a non-empty list")
        
        for i, feat in enumerate(features_list):
            if not isinstance(feat, torch.Tensor):
                raise ValueError(f"Feature {i} must be a torch.Tensor")
            if feat.dim() != 2:
                raise ValueError(f"Feature {i} must be 2D tensor")
            if feat.shape[0] == 0 or feat.shape[1] == 0:
                raise ValueError(f"Feature {i} has invalid shape: {feat.shape}")
        
        # Validate type_mask
        type_mask = data['type_mask']
        if not isinstance(type_mask, torch.Tensor):
            raise ValueError("type_mask must be a torch.Tensor")
        if type_mask.dim() != 1:
            raise ValueError("type_mask must be 1D tensor")
        
        # Validate labels
        labels = data['labels']
        if not isinstance(labels, torch.Tensor):
            raise ValueError("labels must be a torch.Tensor")
        if labels.shape[0] != type_mask.shape[0]:
            raise ValueError("labels and type_mask must have same length")
        
        # Validate split indices
        for split_name in ['train_idx', 'val_idx', 'test_idx']:
            split_idx = data[split_name]
            if not isinstance(split_idx, (torch.Tensor, np.ndarray, list)):
                raise ValueError(f"{split_name} must be tensor, array, or list")
            if len(split_idx) == 0:
                raise ValueError(f"{split_name} cannot be empty")
        
        # Check for overlap in splits
        train_set = set(data['train_idx'].tolist() if hasattr(data['train_idx'], 'tolist') else data['train_idx'])
        val_set = set(data['val_idx'].tolist() if hasattr(data['val_idx'], 'tolist') else data['val_idx'])
        test_set = set(data['test_idx'].tolist() if hasattr(data['test_idx'], 'tolist') else data['test_idx'])
        
        if train_set & val_set:
            logger.warning("Train and validation sets have overlapping indices")
        if train_set & test_set:
            logger.warning("Train and test sets have overlapping indices")
        if val_set & test_set:
            logger.warning("Validation and test sets have overlapping indices")
        
        # Validate metapath instances
        metapath_instances = data['metapath_instances']
        if not isinstance(metapath_instances, (list, tuple)):
            raise ValueError("metapath_instances must be a list")
        
        logger.info(f"Dataset validation passed: {len(features_list)} node types, {type_mask.shape[0]} nodes")
        return True
    
    @staticmethod
    def validate_metapath_config(config: Dict[str, Any]) -> bool:
        """Validate metapath configuration"""
        if 'metapaths' not in config:
            raise ValueError("Missing 'metapaths' key in config")
        
        metapaths = config['metapaths']
        if not isinstance(metapaths, list) or len(metapaths) == 0:
            raise ValueError("metapaths must be a non-empty list")
        
        for i, metapath in enumerate(metapaths):
            if not isinstance(metapath, (list, tuple)) or len(metapath) < 2:
                raise ValueError(f"Metapath {i} must be a list/tuple with at least 2 elements")
        
        if 'etypes_lists' in config:
            etypes_lists = config['etypes_lists']
            if len(etypes_lists) != len(metapaths):
                raise ValueError("etypes_lists length must match metapaths length")
        
        logger.info(f"Metapath config validation passed: {len(metapaths)} metapaths")
        return True
    
    @staticmethod
    def validate_batch_data(batch_graphs: List, batch_instances: List, 
                          target_idx_lists: List, batch_nodes: torch.Tensor) -> bool:
        """Validate batch data consistency"""
        if not batch_graphs or not batch_instances or not target_idx_lists:
            raise ValueError("Batch data cannot be empty")
        
        if len(batch_graphs) != len(batch_instances) or len(batch_graphs) != len(target_idx_lists):
            raise ValueError("Batch data components must have same length")
        
        for i, (g, instances, targets) in enumerate(zip(batch_graphs, batch_instances, target_idx_lists)):
            if g.num_edges() != instances.shape[0]:
                logger.warning(f"Graph {i}: edges ({g.num_edges()}) != instances ({instances.shape[0]})")
            
            if len(targets) != len(batch_nodes):
                raise ValueError(f"Target indices {i} length mismatch")
        
        return True

class ModelMonitor:
    """Monitor model health and performance during training"""
    
    def __init__(self):
        self.history = {
            'loss': [],
            'accuracy': [],
            'memory_usage': [],
            'gradient_norms': [],
            'learning_rates': []
        }
        self.anomaly_count = 0
        
    def check_tensors_health(self, tensors: Dict[str, torch.Tensor]) -> bool:
        """Check for NaN, Inf, or unusual values in tensors"""
        healthy = True
        
        for name, tensor in tensors.items():
            if torch.isnan(tensor).any():
                logger.error(f"NaN detected in {name}")
                healthy = False
            
            if torch.isinf(tensor).any():
                logger.error(f"Inf detected in {name}")
                healthy = False
            
            # Check for extremely large values
            max_val = tensor.abs().max().item()
            if max_val > 1e6:
                logger.warning(f"Large values detected in {name}: max={max_val}")
            
            # Check for dead neurons (all zeros)
            if tensor.numel() > 0 and (tensor == 0).all():
                logger.warning(f"All zeros detected in {name}")
        
        return healthy
    
    def check_gradients(self, model: torch.nn.Module) -> Dict[str, float]:
        """Check gradient health and compute statistics"""
        total_norm = 0
        param_count = 0
        zero_grad_count = 0
        
        for name, param in model.named_parameters():
            if param.grad is not None:
                param_norm = param.grad.data.norm(2).item()
                total_norm += param_norm ** 2
                param_count += 1
                
                if param_norm == 0:
                    zero_grad_count += 1
                
                # Check for gradient explosion
                if param_norm > 100:
                    logger.warning(f"Large gradient in {name}: {param_norm}")
        
        total_norm = total_norm ** (1. / 2) if param_count > 0 else 0
        
        stats = {
            'total_norm': total_norm,
            'param_count': param_count,
            'zero_grad_ratio': zero_grad_count / max(param_count, 1)
        }
        
        if stats['zero_grad_ratio'] > 0.5:
            logger.warning(f"High ratio of zero gradients: {stats['zero_grad_ratio']:.2f}")
        
        return stats
    
    def log_memory_usage(self, device: torch.device) -> Dict[str, float]:
        """Log memory usage statistics"""
        memory_stats = {}
        
        # System memory
        memory_stats['system_ram_percent'] = psutil.virtual_memory().percent
        memory_stats['system_ram_gb'] = psutil.virtual_memory().used / (1024**3)
        
        # GPU memory if available
        if device.type == 'cuda' and torch.cuda.is_available():
            memory_stats['gpu_allocated_gb'] = torch.cuda.memory_allocated(device) / (1024**3)
            memory_stats['gpu_reserved_gb'] = torch.cuda.memory_reserved(device) / (1024**3)
            memory_stats['gpu_max_allocated_gb'] = torch.cuda.max_memory_allocated(device) / (1024**3)
        
        # Log warnings for high memory usage
        if memory_stats['system_ram_percent'] > 90:
            logger.warning(f"High system RAM usage: {memory_stats['system_ram_percent']:.1f}%")
        
        if 'gpu_allocated_gb' in memory_stats and memory_stats['gpu_allocated_gb'] > 10:
            logger.warning(f"High GPU memory usage: {memory_stats['gpu_allocated_gb']:.2f} GB")
        
        return memory_stats
    
    def update_history(self, metrics: Dict[str, float]):
        """Update training history"""
        for key, value in metrics.items():
            if key in self.history:
                self.history[key].append(value)
    
    def detect_anomalies(self, current_loss: float, window_size: int = 10) -> bool:
        """Detect training anomalies"""
        if len(self.history['loss']) < window_size:
            return False
        
        recent_losses = self.history['loss'][-window_size:]
        mean_loss = np.mean(recent_losses)
        std_loss = np.std(recent_losses)
        
        # Check for sudden loss spikes
        if current_loss > mean_loss + 3 * std_loss:
            self.anomaly_count += 1
            logger.warning(f"Loss spike detected: {current_loss:.4f} vs recent mean {mean_loss:.4f}")
            return True
        
        # Check for loss stagnation
        if len(recent_losses) >= window_size and std_loss < 1e-6:
            logger.warning("Loss stagnation detected")
            return True
        
        return False

class PerformanceProfiler:
    """Profile model performance and bottlenecks"""
    
    def __init__(self):
        self.timings = {}
        self.call_counts = {}
    
    def __enter__(self):
        self.start_time = torch.cuda.Event(enable_timing=True) if torch.cuda.is_available() else None
        if self.start_time:
            self.start_time.record()
        else:
            import time
            self.start_time = time.time()
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        if isinstance(self.start_time, torch.cuda.Event):
            end_time = torch.cuda.Event(enable_timing=True)
            end_time.record()
            torch.cuda.synchronize()
            elapsed = self.start_time.elapsed_time(end_time) / 1000.0  # Convert to seconds
        else:
            import time
            elapsed = time.time() - self.start_time
        
        return elapsed
    
    def time_function(self, func_name: str):
        """Decorator to time function execution"""
        def decorator(func):
            def wrapper(*args, **kwargs):
                with self as profiler:
                    result = func(*args, **kwargs)
                    elapsed = profiler.__exit__(None, None, None)
                
                if func_name not in self.timings:
                    self.timings[func_name] = []
                    self.call_counts[func_name] = 0
                
                self.timings[func_name].append(elapsed)
                self.call_counts[func_name] += 1
                
                return result
            return wrapper
        return decorator
    
    def get_stats(self) -> Dict[str, Dict[str, float]]:
        """Get timing statistics"""
        stats = {}
        for func_name, times in self.timings.items():
            stats[func_name] = {
                'count': self.call_counts[func_name],
                'total_time': sum(times),
                'avg_time': np.mean(times),
                'std_time': np.std(times),
                'min_time': min(times),
                'max_time': max(times)
            }
        return stats
    
    def print_stats(self):
        """Print timing statistics"""
        stats = self.get_stats()
        logger.info("=== Performance Statistics ===")
        for func_name, stat in stats.items():
            logger.info(f"{func_name}: avg={stat['avg_time']:.4f}s, "
                       f"total={stat['total_time']:.2f}s, calls={stat['count']}")

# Global instances
data_validator = DataValidator()
model_monitor = ModelMonitor()
performance_profiler = PerformanceProfiler() 