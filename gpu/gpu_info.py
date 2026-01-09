"""
GPU 信息获取模块
================

提供多种方法获取 GPU 设备信息，包括：
- PyTorch 方法
- Triton Driver 方法
- nvidia-smi 方法

使用方法：
    from gpu_info import get_gpu_info, print_gpu_info
    
    # 获取 GPU 信息字典
    info = get_gpu_info(device_index=0)
    
    # 打印 GPU 信息
    print_gpu_info(device_index=0)
"""

import torch
from typing import Dict, Optional, Any


def get_gpu_info_pytorch(device_index: int = 0) -> Dict[str, Any]:
    """使用 PyTorch 获取 GPU 信息
    
    参数:
        device_index: GPU 设备索引，默认为 0
    
    返回:
        包含 GPU 信息的字典
    """
    info = {
        'method': 'PyTorch',
        'available': False,
        'device_index': device_index,
    }
    
    if not torch.cuda.is_available():
        info['error'] = 'CUDA 不可用'
        return info
    
    try:
        info['available'] = True
        info['device_name'] = torch.cuda.get_device_name(device_index)
        props = torch.cuda.get_device_properties(device_index)
        info['device_properties'] = str(props)
        
        # 显存信息
        info['total_memory'] = props.total_memory
        info['total_memory_gb'] = props.total_memory / (1024**3)
        info['allocated_memory'] = torch.cuda.memory_allocated(device_index)
        info['allocated_memory_gb'] = info['allocated_memory'] / (1024**3)
        info['reserved_memory'] = torch.cuda.memory_reserved(device_index)
        info['reserved_memory_gb'] = info['reserved_memory'] / (1024**3)
        info['free_memory'] = info['total_memory'] - info['reserved_memory']
        info['free_memory_gb'] = info['free_memory'] / (1024**3)
        
        # 计算能力
        capability = torch.cuda.get_device_capability(device_index)
        info['compute_capability'] = f"{capability[0]}.{capability[1]}"
        info['compute_capability_major'] = capability[0]
        info['compute_capability_minor'] = capability[1]
        
        # 其他属性
        info['multi_processor_count'] = props.multi_processor_count
        if hasattr(props, 'max_threads_per_block'):
            info['max_threads_per_block'] = props.max_threads_per_block
        info['warp_size'] = props.warp_size
        
        # 如果有 L2_cache_size 属性（注意：PyTorch 使用大写 L）
        if hasattr(props, 'L2_cache_size'):
            info['l2_cache_size'] = props.L2_cache_size
            info['l2_cache_size_mb'] = props.L2_cache_size / (1024**2)
        
    except Exception as e:
        info['error'] = str(e)
    
    return info


def get_gpu_info_triton(device_index: int = 0) -> Dict[str, Any]:
    """使用 Triton Driver 获取 GPU 信息
    
    参数:
        device_index: GPU 设备索引，默认为 0
    
    返回:
        包含 GPU 信息的字典
    """
    info = {
        'method': 'Triton Driver',
        'available': False,
        'device_index': device_index,
    }
    
    try:
        from triton.runtime import driver
        properties = driver.active.utils.get_device_properties(device_index)
        info['available'] = True
        info['properties'] = properties
        info['available_keys'] = list(properties.keys())
        
        # 尝试获取显存信息（Triton 可能没有这个字段）
        memory_keys = ['total_memory', 'totalMemory', 'totalGlobalMem', 'global_memory', 'memory']
        for key in memory_keys:
            if key in properties:
                info['total_memory'] = properties[key]
                info['total_memory_gb'] = properties[key] / (1024**3)
                info['memory_key'] = key
                break
        
        # 其他属性
        if 'multiprocessor_count' in properties:
            info['multi_processor_count'] = properties['multiprocessor_count']
        if 'max_num_regs' in properties:
            info['max_num_regs'] = properties['max_num_regs']
        if 'max_shared_mem' in properties:
            info['max_shared_mem'] = properties['max_shared_mem']
            info['max_shared_mem_kb'] = properties['max_shared_mem'] / 1024
        if 'warpSize' in properties:
            info['warp_size'] = properties['warpSize']
        if 'sm_clock_rate' in properties:
            info['sm_clock_rate'] = properties['sm_clock_rate']
        if 'mem_clock_rate' in properties:
            info['mem_clock_rate'] = properties['mem_clock_rate']
        if 'mem_bus_width' in properties:
            info['mem_bus_width'] = properties['mem_bus_width']
        
        # 尝试获取 L2 缓存大小（Triton 可能没有这个字段）
        l2_cache_keys = ['l2_cache_size', 'L2_cache_size', 'l2CacheSize', 'L2CacheSize']
        for key in l2_cache_keys:
            if key in properties:
                info['l2_cache_size'] = properties[key]
                info['l2_cache_size_mb'] = properties[key] / (1024**2)
                info['l2_cache_key'] = key
                break
            
    except ImportError:
        info['error'] = 'Triton 不可用'
    except Exception as e:
        info['error'] = str(e)
    
    return info


def get_gpu_info_nvidia_smi(device_index: int = 0) -> Dict[str, Any]:
    """使用 nvidia-smi 命令获取 GPU 信息
    
    参数:
        device_index: GPU 设备索引，默认为 0
    
    返回:
        包含 GPU 信息的字典
    """
    info = {
        'method': 'nvidia-smi',
        'available': False,
        'device_index': device_index,
    }
    
    try:
        import subprocess
        result = subprocess.run(
            ['nvidia-smi', '--query-gpu=index,name,memory.total,memory.free,memory.used,compute_cap', 
             '--format=csv,noheader,nounits'],
            capture_output=True, text=True, timeout=5
        )
        
        if result.returncode == 0:
            lines = result.stdout.strip().split('\n')
            if device_index < len(lines):
                gpu_info = [item.strip() for item in lines[device_index].split(',')]
                info['available'] = True
                info['device_index_smi'] = int(gpu_info[0])
                info['device_name'] = gpu_info[1]
                info['total_memory_mb'] = int(gpu_info[2])
                info['total_memory'] = int(gpu_info[2]) * 1024 * 1024
                info['total_memory_gb'] = int(gpu_info[2]) / 1024
                info['free_memory_mb'] = int(gpu_info[3])
                info['free_memory'] = int(gpu_info[3]) * 1024 * 1024
                info['free_memory_gb'] = int(gpu_info[3]) / 1024
                info['used_memory_mb'] = int(gpu_info[4])
                info['used_memory'] = int(gpu_info[4]) * 1024 * 1024
                info['used_memory_gb'] = int(gpu_info[4]) / 1024
                if len(gpu_info) > 5:
                    info['compute_capability'] = gpu_info[5].strip()
            else:
                info['error'] = f'设备索引 {device_index} 超出范围'
        else:
            info['error'] = f'nvidia-smi 命令执行失败: {result.stderr}'
            
    except FileNotFoundError:
        info['error'] = 'nvidia-smi 命令不可用'
    except subprocess.TimeoutExpired:
        info['error'] = 'nvidia-smi 命令超时'
    except Exception as e:
        info['error'] = str(e)
    
    return info


def get_gpu_info(device_index: int = 0, methods: Optional[list] = None) -> Dict[str, Any]:
    """获取 GPU 信息（综合所有方法）
    
    参数:
        device_index: GPU 设备索引，默认为 0
        methods: 要使用的方法列表，可选 ['pytorch', 'triton', 'nvidia_smi']
                如果为 None，则使用所有方法
    
    返回:
        包含所有方法 GPU 信息的字典
    """
    if methods is None:
        methods = ['pytorch', 'triton', 'nvidia_smi']
    
    result = {
        'device_index': device_index,
        'methods': {}
    }
    
    if 'pytorch' in methods:
        result['methods']['pytorch'] = get_gpu_info_pytorch(device_index)
    
    if 'triton' in methods:
        result['methods']['triton'] = get_gpu_info_triton(device_index)
    
    if 'nvidia_smi' in methods:
        result['methods']['nvidia_smi'] = get_gpu_info_nvidia_smi(device_index)
    
    # 尝试获取总显存（优先使用 PyTorch）
    total_memory = 0
    if 'pytorch' in result['methods'] and result['methods']['pytorch'].get('available'):
        total_memory = result['methods']['pytorch'].get('total_memory', 0)
    elif 'nvidia_smi' in result['methods'] and result['methods']['nvidia_smi'].get('available'):
        total_memory = result['methods']['nvidia_smi'].get('total_memory', 0)
    
    result['total_memory'] = total_memory
    result['total_memory_gb'] = total_memory / (1024**3) if total_memory > 0 else 0
    
    return result


def print_gpu_info(device_index: int = 0, methods: Optional[list] = None):
    """打印 GPU 信息（格式化输出）
    
    参数:
        device_index: GPU 设备索引，默认为 0
        methods: 要使用的方法列表，可选 ['pytorch', 'triton', 'nvidia_smi']
                如果为 None，则使用所有方法
    """
    info = get_gpu_info(device_index, methods)
    
    print("\n" + "="*60)
    print(f"GPU 设备信息 (设备索引: {device_index})")
    print("="*60)
    
    # PyTorch 方法
    if 'pytorch' in info['methods']:
        pytorch_info = info['methods']['pytorch']
        print("\n【方法1: PyTorch】")
        if pytorch_info.get('available'):
            print(f"CUDA 可用: True")
            print(f"设备名称: {pytorch_info.get('device_name', 'N/A')}")
            print(f"总显存: {pytorch_info.get('total_memory_gb', 0):.2f} GB ({pytorch_info.get('total_memory', 0)} 字节)")
            print(f"已分配显存: {pytorch_info.get('allocated_memory_gb', 0):.2f} GB")
            print(f"已保留显存: {pytorch_info.get('reserved_memory_gb', 0):.2f} GB")
            print(f"可用显存: {pytorch_info.get('free_memory_gb', 0):.2f} GB")
            print(f"计算能力: {pytorch_info.get('compute_capability', 'N/A')}")
            print(f"多处理器数量: {pytorch_info.get('multi_processor_count', 'N/A')}")
            if 'l2_cache_size_mb' in pytorch_info:
                print(f"L2 缓存大小: {pytorch_info['l2_cache_size_mb']:.2f} MB")
        else:
            print(f"CUDA 不可用: {pytorch_info.get('error', 'Unknown error')}")
    
    # Triton 方法
    if 'triton' in info['methods']:
        triton_info = info['methods']['triton']
        print("\n【方法2: Triton Driver】")
        if triton_info.get('available'):
            print(f"设备属性字典: {triton_info.get('properties', {})}")
            
            if 'total_memory' in triton_info:
                print(f"总显存 ({triton_info.get('memory_key', 'N/A')}): {triton_info.get('total_memory_gb', 0):.2f} GB")
            else:
                print("警告: 未找到显存信息字段")
                print(f"可用字段: {triton_info.get('available_keys', [])}")
            
            if 'multi_processor_count' in triton_info:
                print(f"多处理器数量: {triton_info['multi_processor_count']}")
            if 'max_num_regs' in triton_info:
                print(f"最大寄存器数: {triton_info['max_num_regs']}")
            if 'max_shared_mem_kb' in triton_info:
                print(f"最大共享内存: {triton_info['max_shared_mem']} 字节 ({triton_info['max_shared_mem_kb']:.2f} KB)")
            if 'warp_size' in triton_info:
                print(f"Warp 大小: {triton_info['warp_size']}")
            if 'l2_cache_size_mb' in triton_info:
                print(f"L2 缓存大小 ({triton_info.get('l2_cache_key', 'N/A')}): {triton_info['l2_cache_size_mb']:.2f} MB")
        else:
            print(f"Triton 不可用: {triton_info.get('error', 'Unknown error')}")
    
    # nvidia-smi 方法
    if 'nvidia_smi' in info['methods']:
        smi_info = info['methods']['nvidia_smi']
        print("\n【方法3: nvidia-smi】")
        if smi_info.get('available'):
            print(f"GPU {device_index}: {smi_info.get('device_name', 'N/A')}")
            print(f"总显存: {smi_info.get('total_memory_gb', 0):.2f} GB")
            print(f"已使用显存: {smi_info.get('used_memory_gb', 0):.2f} GB")
            print(f"空闲显存: {smi_info.get('free_memory_gb', 0):.2f} GB")
            if 'compute_capability' in smi_info:
                print(f"计算能力: {smi_info['compute_capability']}")
        else:
            print(f"nvidia-smi 不可用: {smi_info.get('error', 'Unknown error')}")
    
    print("="*60 + "\n")


def get_total_memory(device_index: int = 0) -> int:
    """获取 GPU 总显存（字节）
    
    参数:
        device_index: GPU 设备索引，默认为 0
    
    返回:
        总显存大小（字节），如果获取失败返回 0
    """
    info = get_gpu_info(device_index)
    return info.get('total_memory', 0)


def get_total_memory_gb(device_index: int = 0) -> float:
    """获取 GPU 总显存（GB）
    
    参数:
        device_index: GPU 设备索引，默认为 0
    
    返回:
        总显存大小（GB），如果获取失败返回 0.0
    """
    info = get_gpu_info(device_index)
    return info.get('total_memory_gb', 0.0)


def get_l2_cache_size(device_index: int = 0) -> int:
    """获取 GPU L2 缓存大小（字节）
    
    参数:
        device_index: GPU 设备索引，默认为 0
    
    返回:
        L2 缓存大小（字节），如果获取失败返回 0
    """
    info = get_gpu_info(device_index)
    # 优先使用 PyTorch 方法
    if 'pytorch' in info['methods'] and info['methods']['pytorch'].get('available'):
        l2_size = info['methods']['pytorch'].get('l2_cache_size', 0)
        if l2_size > 0:
            return l2_size
    # 其次使用 Triton 方法
    if 'triton' in info['methods'] and info['methods']['triton'].get('available'):
        l2_size = info['methods']['triton'].get('l2_cache_size', 0)
        if l2_size > 0:
            return l2_size
    return 0


def get_l2_cache_size_mb(device_index: int = 0) -> float:
    """获取 GPU L2 缓存大小（MB）
    
    参数:
        device_index: GPU 设备索引，默认为 0
    
    返回:
        L2 缓存大小（MB），如果获取失败返回 0.0
    """
    l2_size_bytes = get_l2_cache_size(device_index)
    return l2_size_bytes / (1024**2) if l2_size_bytes > 0 else 0.0


def get_gpu_properties(device_index: int = 0) -> Dict[str, Any]:
    """获取 GPU 属性（用于内核编译信息显示）
    
    参数:
        device_index: GPU 设备索引，默认为 0
    
    返回:
        包含 GPU 属性的字典，包括：
        - NUM_SM: 多处理器数量
        - NUM_REGS: 每个 SM 的最大寄存器数
        - SIZE_SMEM: 每个 SM 的最大共享内存（字节）
        - WARP_SIZE: Warp 大小
        - L2_CACHE_SIZE: L2 缓存大小（字节，如果可用）
    """
    info = get_gpu_info(device_index)
    properties = {}
    
    # 从 Triton 方法获取（优先，因为这些是内核编译需要的）
    if 'triton' in info['methods'] and info['methods']['triton'].get('available'):
        triton_info = info['methods']['triton']
        if 'multi_processor_count' in triton_info:
            properties['NUM_SM'] = triton_info['multi_processor_count']
        if 'max_num_regs' in triton_info:
            properties['NUM_REGS'] = triton_info['max_num_regs']
        if 'max_shared_mem' in triton_info:
            properties['SIZE_SMEM'] = triton_info['max_shared_mem']
        if 'warp_size' in triton_info:
            properties['WARP_SIZE'] = triton_info['warp_size']
        if 'l2_cache_size' in triton_info:
            properties['L2_CACHE_SIZE'] = triton_info['l2_cache_size']
    
    # 从 PyTorch 方法补充 L2 缓存（如果 Triton 没有）
    if 'L2_CACHE_SIZE' not in properties:
        if 'pytorch' in info['methods'] and info['methods']['pytorch'].get('available'):
            pytorch_info = info['methods']['pytorch']
            if 'l2_cache_size' in pytorch_info:
                properties['L2_CACHE_SIZE'] = pytorch_info['l2_cache_size']
    
    # 如果某些属性缺失，尝试从 PyTorch 补充
    if 'NUM_SM' not in properties:
        if 'pytorch' in info['methods'] and info['methods']['pytorch'].get('available'):
            pytorch_info = info['methods']['pytorch']
            if 'multi_processor_count' in pytorch_info:
                properties['NUM_SM'] = pytorch_info['multi_processor_count']
    
    if 'WARP_SIZE' not in properties:
        if 'pytorch' in info['methods'] and info['methods']['pytorch'].get('available'):
            pytorch_info = info['methods']['pytorch']
            if 'warp_size' in pytorch_info:
                properties['WARP_SIZE'] = pytorch_info['warp_size']
    
    return properties


# 如果作为脚本直接运行，显示 GPU 信息
if __name__ == '__main__':
    import sys
    
    device_index = 0
    if len(sys.argv) > 1:
        try:
            device_index = int(sys.argv[1])
        except ValueError:
            print(f"错误: 无效的设备索引 '{sys.argv[1]}'，使用默认值 0")
    
    print_gpu_info(device_index)
    
    # 也显示字典格式的信息
    print("\n字典格式的 GPU 信息:")
    import json
    info = get_gpu_info(device_index)
    print(json.dumps(info, indent=2, default=str))

