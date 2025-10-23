#!/bin/bash

# Usage: bash recipe_launch_command.sh <cluster-name> <project-id> <workload-name> <output-gs-bucket>

export CLUSTER_NAME=${1}
export PROJECT=${2}
export WORKLOAD_NAME=${3}
export BASE_OUTPUT_DIRECTORY=${4}

xpk workload create \
    --workload=${WORKLOAD_NAME} \
    --cluster=${CLUSTER_NAME} \
    --project=${PROJECT} \
    --zone=us-central1-c \
    --num-slices=1 \
    --priority=very-high \
    --max-restarts=0 \
    --tpu-type=tpu7x-128 \
    --docker-image=gcr.io/tpu-prod-env-one-vm/v7x-libtpu-fix:2025-10-13 \
    --enable-debug-logs \
    --command="set -e && export ENABLE_PATHWAYS_PERSISTENCE='1' && export JAX_PLATFORMS='tpu,cpu' && export ENABLE_PJRT_COMPATIBILITY='true' && export LIBTPU_INIT_ARGS='--xla_tpu_dvfs_p_state=7 --xla_tpu_scoped_vmem_limit_kib=65536 --xla_tpu_impure_enable_packed_bf16_math_ops=true --xla_tpu_enable_sparse_core_reduce_scatter_v2=true --xla_tpu_enable_sparse_core_collective_offload_all_gather=true --xla_tpu_enable_sparse_core_collective_offload_2d_all_gather=true --xla_tpu_enable_all_gather_offload_tracing=true --xla_tpu_use_tc_device_shape_on_sc=True --xla_sc_disable_megacore_partitioning=True --xla_tpu_enable_async_collective_fusion_fuse_all_gather=false --xla_enable_async_all_gather=true --xla_tpu_prefer_async_allgather_to_allreduce=true --xla_tpu_enable_sparse_core_collective_offload_all_reduce=true --xla_tpu_enable_sparse_core_collective_offload_reduce_scatter=true --xla_tpu_enable_sparse_core_collective_offload_3d_all_gather=true --xla_tpu_use_single_sparse_core_for_all_gather_offload=true' && python3 -m MaxText.train MaxText/configs/base.yml model_name='deepseek3-671b' per_device_batch_size=1.0 max_target_length=4096 dcn_pipeline_parallelism=1 dcn_data_parallelism=-1 ici_pipeline_parallelism=1 ici_fsdp_transpose_parallelism=1 ici_fsdp_parallelism=-1 allow_split_physical_axes=True use_iota_embed=True remat_policy='custom' decoder_layer_input='offload' opt_type='adamw' mu_dtype='bfloat16' grad_dtype='bfloat16' megablox=True sparse_matmul=True use_custom_sort_vjp=True fsdp_shard_on_exp=True sa_use_fused_bwd_kernel=True sa_block_q=2048 sa_block_kv=2048 sa_block_q_dkv=2048 sa_block_kv_dkv=2048 sa_block_kv_dkv_compute=2048 sa_block_kv_dq=2048 sa_block_q_dq=2048 attention='flash' tile_batch_seq=512 tile_embed_dim=1024 tile_mlp_dim=2048 tokenizer_path='assets/tokenizer.mistral-v3' dataset_type='synthetic' dataset_name='' dataset_path='gs://max-datasets-rogue' enable_checkpointing=False steps=30 base_output_directory='${BASE_OUTPUT_DIRECTORY}' run_name='${WORKLOAD_NAME}'"
