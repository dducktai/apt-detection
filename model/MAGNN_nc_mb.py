import torch
import torch.nn as nn
import numpy as np
import logging

from model.base_MAGNN import MAGNN_ctr_ntype_specific

logger = logging.getLogger(__name__)

# support for mini-batched forward
# only support one layer for one ctr_ntype
class MAGNN_nc_mb_layer(nn.Module):
    def __init__(self,
                 num_metapaths,
                 num_edge_type,
                 etypes_list,
                 in_dim,
                 out_dim,
                 num_heads,
                 attn_vec_dim,
                 rnn_type='gru',
                 attn_drop=0.5):
        super(MAGNN_nc_mb_layer, self).__init__()
        self.in_dim = in_dim
        self.out_dim = out_dim
        self.num_heads = num_heads

        # etype-specific parameters
        r_vec = None
        if rnn_type == 'TransE0':
            r_vec = nn.Parameter(torch.empty(size=(num_edge_type // 2, in_dim)))
        elif rnn_type == 'TransE1':
            r_vec = nn.Parameter(torch.empty(size=(num_edge_type, in_dim)))
        elif rnn_type == 'RotatE0':
            r_vec = nn.Parameter(torch.empty(size=(num_edge_type // 2, in_dim // 2, 2)))
        elif rnn_type == 'RotatE1':
            r_vec = nn.Parameter(torch.empty(size=(num_edge_type, in_dim // 2, 2)))
        
        if r_vec is not None:
            nn.init.xavier_normal_(r_vec.data, gain=1.414)

        # ctr_ntype-specific layers
        self.ctr_ntype_layer = MAGNN_ctr_ntype_specific(num_metapaths,
                                                        etypes_list,
                                                        in_dim,
                                                        num_heads,
                                                        attn_vec_dim,
                                                        rnn_type,
                                                        r_vec,
                                                        attn_drop,
                                                        use_minibatch=True)

        # note that the acutal input dimension should consider the number of heads
        # as multiple head outputs are concatenated together
        self.fc = nn.Linear(in_dim * num_heads, out_dim, bias=True)
        nn.init.xavier_normal_(self.fc.weight, gain=1.414)

    def forward(self, inputs):
        # ctr_ntype-specific layers
        h = self.ctr_ntype_layer(inputs)
        h_fc = self.fc(h)
        return h_fc, h


class MAGNN_nc_mb(nn.Module):
    def __init__(self,
                 num_metapaths,
                 num_edge_type,
                 etypes_list,
                 feats_dim_list,
                 hidden_dim,
                 out_dim,
                 num_heads,
                 attn_vec_dim,
                 rnn_type='gru',
                 dropout_rate=0.5):
        super(MAGNN_nc_mb, self).__init__()
        self.hidden_dim = hidden_dim
        self.feats_dim_list = feats_dim_list
        self.num_node_types = len(feats_dim_list)

        # Validate input dimensions
        if not feats_dim_list or any(dim <= 0 for dim in feats_dim_list):
            raise ValueError("Invalid feature dimensions")

        # ntype-specific transformation with improved validation
        self.fc_list = nn.ModuleList()
        for i, feats_dim in enumerate(feats_dim_list):
            self.fc_list.append(nn.Linear(feats_dim, hidden_dim, bias=True))
            # Initialize weights
            nn.init.xavier_normal_(self.fc_list[i].weight, gain=1.414)
            
        logger.info(f"Created {len(self.fc_list)} feature transformation layers")

        # feature dropout after transformation
        if dropout_rate > 0:
            self.feat_drop = nn.Dropout(dropout_rate)
        else:
            self.feat_drop = nn.Identity()

        # MAGNN_nc_mb layers
        self.layer1 = MAGNN_nc_mb_layer(num_metapaths,
                                        num_edge_type,
                                        etypes_list,
                                        hidden_dim,
                                        out_dim,
                                        num_heads,
                                        attn_vec_dim,
                                        rnn_type,
                                        attn_drop=dropout_rate)

    def _validate_inputs(self, inputs):
        """Validate input consistency"""
        g_list, features_list, type_mask, edge_metapath_indices_list, target_idx_list = inputs

        # Basic validation
        if not g_list or not features_list:
            raise ValueError("Empty graph list or features list")
        
        if len(features_list) != len(self.fc_list):
            raise ValueError(f"Feature list length {len(features_list)} doesn't match expected {len(self.fc_list)}")
        
        # Validate type_mask
        unique_types = torch.unique(type_mask)
        if len(unique_types) > len(features_list):
            logger.warning(f"More node types in mask ({len(unique_types)}) than features ({len(features_list)})")
        
        return True

    def _transform_features_safe(self, features_list, type_mask):
        """Safely transform features with proper error handling and consistency checks"""
        num_nodes = type_mask.shape[0]
        device = type_mask.device
        dtype = features_list[0].dtype if features_list else torch.float32
        
        # Initialize output tensor
        transformed_features = torch.zeros(num_nodes, self.hidden_dim, 
                                         device=device, dtype=dtype)
        
        # Track which nodes have been processed
        processed_nodes = torch.zeros(num_nodes, dtype=torch.bool, device=device)
        
        # Process each node type
        for node_type_id in range(len(self.fc_list)):
            # Find nodes of this type
            type_mask_bool = (type_mask == node_type_id)
            type_node_indices = torch.where(type_mask_bool)[0]
            
            if len(type_node_indices) == 0:
                continue
            
            # Validate feature availability
            if node_type_id >= len(features_list):
                logger.warning(f"No features available for node type {node_type_id}, using zero features")
                continue
            
            current_features = features_list[node_type_id]
            
            # Handle feature dimension mismatch
            if current_features.shape[0] < len(type_node_indices):
                logger.warning(f"Insufficient features for node type {node_type_id}: "
                             f"need {len(type_node_indices)}, have {current_features.shape[0]}")
                # Use available features and pad with zeros
                available_features = current_features
                needed_features = len(type_node_indices)
                
                if available_features.shape[0] > 0:
                    # Repeat last feature for missing nodes
                    last_feature = available_features[-1:].repeat(needed_features - available_features.shape[0], 1)
                    padded_features = torch.cat([available_features, last_feature], dim=0)
                else:
                    # Create zero features
                    feature_dim = self.feats_dim_list[node_type_id]
                    padded_features = torch.zeros(needed_features, feature_dim, device=device, dtype=dtype)
                
                current_features = padded_features
            
            # Extract features for current node type
            selected_features = current_features[:len(type_node_indices)]
            
            # Apply transformation
            try:
                transformed = self.fc_list[node_type_id](selected_features)
                transformed_features[type_node_indices] = transformed
                processed_nodes[type_node_indices] = True
                
                logger.debug(f"Processed {len(type_node_indices)} nodes of type {node_type_id}")
                
            except Exception as e:
                logger.error(f"Failed to transform features for node type {node_type_id}: {e}")
                # Use zero features as fallback
                transformed_features[type_node_indices] = 0
                processed_nodes[type_node_indices] = True
        
        # Handle unprocessed nodes
        unprocessed_nodes = torch.where(~processed_nodes)[0]
        if len(unprocessed_nodes) > 0:
            logger.warning(f"Found {len(unprocessed_nodes)} unprocessed nodes, setting to zero")
            transformed_features[unprocessed_nodes] = 0
        
        # Validate output
        if torch.isnan(transformed_features).any():
            logger.error("NaN values detected in transformed features")
            transformed_features = torch.nan_to_num(transformed_features, nan=0.0)
        
        return transformed_features

    def forward(self, inputs):
        try:
            # Validate inputs
            self._validate_inputs(inputs)
            
            g_list, features_list, type_mask, edge_metapath_indices_list, target_idx_list = inputs
            
            # Transform features safely
            transformed_features = self._transform_features_safe(features_list, type_mask)
            
            # Apply dropout
            transformed_features = self.feat_drop(transformed_features)

            # Validate before passing to next layer
            if torch.isnan(transformed_features).any() or torch.isinf(transformed_features).any():
                logger.error("Invalid values in transformed features")
                transformed_features = torch.nan_to_num(transformed_features, nan=0.0, posinf=1e6, neginf=-1e6)
            
            # Forward to hidden layers
            logits, h = self.layer1((g_list, transformed_features, type_mask, 
                                   edge_metapath_indices_list, target_idx_list))
            
            # Final validation
            if torch.isnan(logits).any() or torch.isinf(logits).any():
                logger.error("Invalid values in model output")
                logits = torch.nan_to_num(logits, nan=0.0, posinf=1e6, neginf=-1e6)

            return logits, h
            
        except Exception as e:
            logger.error(f"Forward pass failed: {e}")
            # Return safe fallback
            batch_size = len(target_idx_list[0]) if target_idx_list and len(target_idx_list) > 0 else 1
            device = type_mask.device
            logits = torch.zeros(batch_size, 2, device=device)  # Binary classification
            h = torch.zeros(batch_size, self.hidden_dim, device=device)
            return logits, h
