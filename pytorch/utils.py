"""
实验工具函数
提供统一的IR提取、可视化和性能测试功能
"""

import torch
import torch.nn as nn
import os
import time
import shutil
from pathlib import Path
from typing import Tuple, Optional, Dict, Any
import json


def print_section(title: str, width: int = 80):
    """打印章节标题"""
    print("\n" + "=" * width)
    print(f"  {title}")
    print("=" * width + "\n")


def setup_output_dir(experiment_name: str, base_dir: str = "experiment_outputs", add_timestamp: bool = True) -> Path:
    """设置实验输出目录
    
    Args:
        experiment_name: 实验名称
        base_dir: 基础目录
        add_timestamp: 是否在目录名中添加时间戳
    """
    if add_timestamp:
        import datetime
        timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        output_dir = Path(base_dir) / f"{experiment_name}_{timestamp}"
    else:
        output_dir = Path(base_dir) / experiment_name
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # 注意：不再在顶层创建子目录
    # 所有文件都保存在具体的实验子目录下（如 exp1_1/dynamo/）
    # 这样可以避免创建空的顶层目录
    
    return output_dir


def export_dynamo_fx(model: nn.Module, example_inputs: Tuple, output_dir: Path, 
                     prefix: str = "fx_dynamo", experiment_subdir: str = None) -> Optional[Any]:
    """导出 TorchDynamo FX Graph
    
    Args:
        model: PyTorch 模型
        example_inputs: 示例输入
        output_dir: 输出目录（实验组目录）
        prefix: 文件前缀
        experiment_subdir: 实验子目录（如 "exp1_1"），如果提供，会在该子目录下创建 dynamo 目录
    """
    try:
        import torch._dynamo as dynamo
        
        print(f"使用 torch._dynamo.export() 导出 FX Graph...")
        gm, guards = dynamo.export(model, *example_inputs)
        
        print(f"  ✅ Graph Module 类型: {type(gm)}")
        print(f"  ✅ 节点数量: {len(list(gm.graph.nodes))}")
        
        # 确定保存路径：如果提供了 experiment_subdir，在该子目录下创建 dynamo 目录
        if experiment_subdir:
            save_dir = output_dir / experiment_subdir / "dynamo"
            save_dir.mkdir(parents=True, exist_ok=True)
        else:
            save_dir = output_dir / "dynamo"
        
        # 保存文本表示
        txt_path = save_dir / f"{prefix}.txt"
        with open(txt_path, 'w', encoding='utf-8') as f:
            f.write("TorchDynamo FX Graph\n")
            f.write("=" * 80 + "\n\n")
            f.write("图结构:\n")
            f.write("-" * 80 + "\n")
            f.write(str(gm.graph))
            f.write("\n\n代码:\n")
            f.write("-" * 80 + "\n")
            f.write(str(gm.code))
        print(f"  ✅ 文本已保存到: {txt_path}")
        
        # 保存 Python 代码
        py_path = save_dir / f"{prefix}.py"
        with open(py_path, 'w', encoding='utf-8') as f:
            f.write(f"# TorchDynamo FX Graph 代码 - {prefix}\n")
            f.write("# 由实验框架生成\n\n")
            f.write(str(gm.code))
        print(f"  ✅ Python 代码已保存到: {py_path}")
        
        # 尝试生成可视化
        try:
            from torch.fx.passes.graph_drawer import FxGraphDrawer
            drawer = FxGraphDrawer(gm, prefix)
            dot_graph = drawer.get_dot_graph()
            svg_path = save_dir / f"{prefix}.svg"
            dot_graph.write_svg(str(svg_path))
            print(f"  ✅ SVG 可视化已保存到: {svg_path}")
            
            # 保存 DOT
            dot_path = save_dir / f"{prefix}.dot"
            with open(dot_path, 'w', encoding='utf-8') as f:
                f.write(str(dot_graph))
            print(f"  ✅ DOT 文件已保存到: {dot_path}")
        except Exception as e:
            print(f"  ⚠️  可视化失败: {e}")
        
        return gm
        
    except Exception as e:
        print(f"  ❌ 导出失败: {e}")
        return None


def export_aot_autograd_fx(model: nn.Module, example_inputs: Tuple, output_dir: Path,
                           prefix: str = "fx_aot", experiment_subdir: str = None) -> Tuple[Optional[Any], Optional[Any]]:
    """导出 AOTAutograd Forward 和 Backward FX Graph"""
    try:
        from torch._functorch.aot_autograd import aot_function
        from torch._subclasses.fake_tensor import FakeTensorMode
        
        fw_graph = None
        bw_graph = None
        
        def fw_compiler(gm, _):
            nonlocal fw_graph
            fw_graph = gm
            return gm.forward
        
        def bw_compiler(gm, _):
            nonlocal bw_graph
            bw_graph = gm
            return gm.forward
        
        def model_fn(*args):
            return model(*args)
        
        # 方法1: 尝试使用FakeTensorMode
        try:
            with FakeTensorMode(allow_non_fake_inputs=True) as fake_mode:
                # 将输入转换为FakeTensor
                fake_inputs = tuple(
                    fake_mode.from_tensor(inp) if isinstance(inp, torch.Tensor) else inp
                    for inp in example_inputs
                )
                
                compiled = aot_function(
                    model_fn,
                    fw_compiler=fw_compiler,
                    bw_compiler=bw_compiler,
                )
                
                # 触发运行以捕获图
                result = compiled(*fake_inputs)
                
                # 如果有需要梯度的输入，触发backward
                if any(hasattr(inp, 'requires_grad') and inp.requires_grad for inp in fake_inputs if hasattr(inp, 'requires_grad')):
                    if hasattr(result, 'sum'):
                        result.sum().backward()
                    elif hasattr(result, 'backward'):
                        result.backward()
                
                if fw_graph is None:
                    raise Exception("aot_function未捕获Forward图")
                if bw_graph is None:
                    print("  ⚠️  未捕获Backward图，但Forward图已捕获，将继续保存Forward图")
                    
        except Exception as e1:
            # FakeTensorMode失败，尝试直接使用aot_function（可能在某些情况下工作）
            print(f"  ⚠️  FakeTensorMode方法失败: {e1}")
            print("  💡 尝试直接使用aot_function...")
            
            try:
                compiled = aot_function(
                    model_fn,
                    fw_compiler=fw_compiler,
                    bw_compiler=bw_compiler,
                )
                
                # 触发运行以捕获图
                result = compiled(*example_inputs)
                
                # 如果有需要梯度的输入，触发backward
                if any(hasattr(inp, 'requires_grad') and inp.requires_grad for inp in example_inputs if hasattr(inp, 'requires_grad')):
                    if hasattr(result, 'sum'):
                        result.sum().backward()
                    elif hasattr(result, 'backward'):
                        result.backward()
                
                if fw_graph is None:
                    raise Exception("aot_function未捕获Forward图")
                if bw_graph is None:
                    print("  ⚠️  未捕获Backward图，但Forward图已捕获，将继续保存Forward图")
                    
            except Exception as e2:
                print(f"  ⚠️  直接aot_function也失败: {e2}")
                print("  💡 提示：AOTAutograd导出可能因为FakeTensor限制而失败")
                print("  💡 这是PyTorch的已知限制，不影响教学目的")
                return None, None
        
        # 确定保存路径
        if experiment_subdir:
            save_dir = output_dir / experiment_subdir / "aot_autograd"
            save_dir.mkdir(parents=True, exist_ok=True)
        else:
            save_dir = output_dir / "aot_autograd"
        
        # 保存 Forward Graph
        fwd_txt_path = save_dir / f"{prefix}_fwd.txt"
        with open(fwd_txt_path, 'w', encoding='utf-8') as f:
            f.write("AOTAutograd Forward FX Graph\n")
            f.write("=" * 80 + "\n\n")
            f.write("图结构:\n")
            f.write("-" * 80 + "\n")
            f.write(str(fw_graph.graph))
            f.write("\n\n代码:\n")
            f.write("-" * 80 + "\n")
            f.write(str(fw_graph.code))
        print(f"  ✅ Forward Graph 已保存到: {fwd_txt_path}")
        
        # 保存 Forward Graph Python 代码
        fwd_py_path = save_dir / f"{prefix}_fwd.py"
        with open(fwd_py_path, 'w', encoding='utf-8') as f:
            f.write(f"# AOTAutograd Forward FX Graph 代码 - {prefix}\n")
            f.write("# 由实验框架生成\n\n")
            f.write(str(fw_graph.code))
        print(f"  ✅ Forward Graph Python 代码已保存到: {fwd_py_path}")
        
        # 保存 Backward Graph（如果存在）
        if bw_graph is not None:
            # 获取 backward graph 的代码，并将函数名从 forward 改为 backward
            bw_code_str = str(bw_graph.code)
            # 替换函数定义：def forward -> def backward
            # 注意：FX Graph 对象总是使用 forward 方法，但这是 backward 计算，所以改为 backward 更清晰
            bw_code_str = bw_code_str.replace("def forward(self", "def backward(self")
            
            bwd_txt_path = save_dir / f"{prefix}_bwd.txt"
            with open(bwd_txt_path, 'w', encoding='utf-8') as f:
                f.write("AOTAutograd Backward FX Graph\n")
                f.write("=" * 80 + "\n\n")
                f.write("图结构:\n")
                f.write("-" * 80 + "\n")
                f.write(str(bw_graph.graph))
                f.write("\n\n代码:\n")
                f.write("-" * 80 + "\n")
                f.write(bw_code_str)
            print(f"  ✅ Backward Graph 已保存到: {bwd_txt_path}")
            
            # 保存 Backward Graph Python 代码
            bwd_py_path = save_dir / f"{prefix}_bwd.py"
            with open(bwd_py_path, 'w', encoding='utf-8') as f:
                f.write(f"# AOTAutograd Backward FX Graph 代码 - {prefix}\n")
                f.write("# 由实验框架生成\n")
                f.write("# 注意：虽然 FX Graph 对象使用 forward 方法，但这是 backward 计算图\n")
                f.write("# 函数名已改为 backward 以提高可读性\n\n")
                f.write(bw_code_str)
            print(f"  ✅ Backward Graph Python 代码已保存到: {bwd_py_path}")
        else:
            print("  ⚠️  Backward Graph 未捕获，只保存 Forward Graph")
        
        # 统计信息
        fw_nodes = len(list(fw_graph.graph.nodes)) if fw_graph else 0
        bw_nodes = len(list(bw_graph.graph.nodes)) if bw_graph else 0
        print(f"  📊 Forward 节点数: {fw_nodes}, Backward 节点数: {bw_nodes}")
        
        # 尝试生成可视化
        try:
            from torch.fx.passes.graph_drawer import FxGraphDrawer
            
            # Forward 图可视化
            if fw_graph:
                fwd_drawer = FxGraphDrawer(fw_graph, f"{prefix}_fwd")
                fwd_dot = fwd_drawer.get_dot_graph()
                fwd_svg_path = save_dir / f"{prefix}_fwd.svg"
                fwd_dot.write_svg(str(fwd_svg_path))
                print(f"  ✅ Forward Graph SVG 已保存到: {fwd_svg_path}")
                
                fwd_dot_path = save_dir / f"{prefix}_fwd.dot"
                with open(fwd_dot_path, 'w', encoding='utf-8') as f:
                    f.write(str(fwd_dot))
                print(f"  ✅ Forward Graph DOT 已保存到: {fwd_dot_path}")
            
            # Backward 图可视化
            if bw_graph:
                bwd_drawer = FxGraphDrawer(bw_graph, f"{prefix}_bwd")
                bwd_dot = bwd_drawer.get_dot_graph()
                bwd_svg_path = save_dir / f"{prefix}_bwd.svg"
                bwd_dot.write_svg(str(bwd_svg_path))
                print(f"  ✅ Backward Graph SVG 已保存到: {bwd_svg_path}")
                
                bwd_dot_path = save_dir / f"{prefix}_bwd.dot"
                with open(bwd_dot_path, 'w', encoding='utf-8') as f:
                    f.write(str(bwd_dot))
                print(f"  ✅ Backward Graph DOT 已保存到: {bwd_dot_path}")
            
        except Exception as e:
            print(f"  ⚠️  可视化失败: {e}")
        
        return fw_graph, bw_graph
        
    except Exception as e:
        print(f"  ❌ AOTAutograd 导出失败: {e}")
        return None, None


def run_inductor_compilation(model: nn.Module, example_inputs: Tuple, 
                             output_dir: Path, prefix: str = "inductor", 
                             experiment_subdir: str = None,
                             extract_low_level_ir: bool = True):
    """运行 Inductor 编译并收集信息
    
    Args:
        model: PyTorch模型
        example_inputs: 示例输入
        output_dir: 输出目录
        prefix: 文件前缀
        experiment_subdir: 实验子目录
        extract_low_level_ir: 是否提取底层IR（PTX、SASS、MLIR等）
    """
    print("运行 torch.compile (Inductor 后端)...")
    
    # 保存原始环境变量
    original_torch_logs = os.environ.get("TORCH_LOGS", "")
    original_inductor_debug = os.environ.get("TORCHINDUCTOR_DEBUG", "")
    
    try:
        # 启用 Inductor 调试
        os.environ["TORCH_LOGS"] = "+inductor"
        os.environ["TORCHINDUCTOR_DEBUG"] = "1"
        
        # 确定日志保存路径
        if experiment_subdir:
            log_dir = output_dir / experiment_subdir / "inductor"
        else:
            log_dir = output_dir / "inductor"
        log_dir.mkdir(parents=True, exist_ok=True)
        log_file_path = log_dir / f"{prefix}_debug.log"
        
        # 捕获标准输出和标准错误到日志文件
        import sys
        from contextlib import redirect_stdout, redirect_stderr
        from io import StringIO
        
        log_buffer = StringIO()
        
        # 编译和运行（日志会被捕获）
        with open(log_file_path, 'w', encoding='utf-8') as log_file:
            # 重定向标准输出和标准错误
            old_stdout = sys.stdout
            old_stderr = sys.stderr
            
            try:
                sys.stdout = log_file
                sys.stderr = log_file
                
                print("=" * 80)
                print("Inductor 调试日志")
                print("=" * 80)
                print(f"环境变量:")
                print(f"  TORCH_LOGS={os.environ.get('TORCH_LOGS', '')}")
                print(f"  TORCHINDUCTOR_DEBUG={os.environ.get('TORCHINDUCTOR_DEBUG', '')}")
                print("=" * 80)
                print()
                
                compiled = torch.compile(model, backend="inductor", fullgraph=True)
                
                # 运行以触发编译
                result = compiled(*example_inputs)
                print(f"✅ 编译完成，输出形状: {result.shape if hasattr(result, 'shape') else type(result)}")
                
            finally:
                sys.stdout = old_stdout
                sys.stderr = old_stderr
        
        print(f"  ✅ 编译完成，输出形状: {result.shape if hasattr(result, 'shape') else type(result)}")
        print(f"  📝 调试日志已保存到: {log_file_path}")
        
        # 尝试查找 Inductor 输出文件
        import getpass
        user = getpass.getuser()
        inductor_tmp_dir = Path(f"/tmp/torchinductor_{user}")
        
        if inductor_tmp_dir.exists():
            print(f"  📁 找到 Inductor 输出目录: {inductor_tmp_dir}")
            
            # 递归查找所有文件（不只是顶层）
            all_files = list(inductor_tmp_dir.rglob("*"))
            files = [f for f in all_files if f.is_file()]
            dirs = [d for d in all_files if d.is_dir()]
            print(f"  📊 找到 {len(files)} 个文件, {len(dirs)} 个目录")
            
            # 确定保存路径
            if experiment_subdir:
                save_dir = output_dir / experiment_subdir / "inductor"
                save_dir.mkdir(parents=True, exist_ok=True)
            else:
                save_dir = output_dir / "inductor"
            
            # 保存文件列表和实际内容
            file_list_path = save_dir / f"{prefix}_files.txt"
            with open(file_list_path, 'w', encoding='utf-8') as f:
                f.write("Inductor 生成的文件列表\n")
                f.write("=" * 80 + "\n\n")
                
                # 按文件类型分类
                py_files = [f for f in files if f.suffix == '.py']
                json_files = [f for f in files if f.suffix == '.json']
                best_config_files = [f for f in files if f.name.endswith('.best_config')]
                cubin_files = [f for f in files if f.suffix == '.cubin']
                other_files = [f for f in files if f.suffix not in ['.py', '.json'] and not f.name.endswith('.best_config') and f.suffix != '.cubin']
                
                file_count = 0
                copied_count = 0
                
                # 保存Python文件（优先）
                if py_files:
                    f.write("Python文件:\n")
                    f.write("-" * 80 + "\n")
                    for src_file in sorted(py_files)[:20]:  # 限制前20个
                        rel_path = src_file.relative_to(inductor_tmp_dir)
                        f.write(f"{rel_path}\n")
                        file_count += 1
                        
                        # 复制前10个Python文件的内容
                        if copied_count < 10:
                            try:
                                content_path = save_dir / f"{prefix}_{rel_path.name}"
                                content_path.parent.mkdir(parents=True, exist_ok=True)
                                shutil.copy2(src_file, content_path)
                                f.write(f"  → 已复制到: {content_path.name}\n")
                                copied_count += 1
                            except Exception as e:
                                f.write(f"  → 复制失败: {e}\n")
                
                # 保存JSON文件（kernel元数据）
                if json_files:
                    f.write(f"\nJSON文件（Kernel元数据）:\n")
                    f.write("-" * 80 + "\n")
                    json_count = 0
                    for src_file in sorted(json_files)[:10]:  # 限制前10个
                        rel_path = src_file.relative_to(inductor_tmp_dir)
                        f.write(f"{rel_path}\n")
                        file_count += 1
                        json_count += 1
                        
                        # 复制前5个JSON文件
                        if json_count <= 5:
                            try:
                                json_dir = save_dir / "json_metadata"
                                json_dir.mkdir(parents=True, exist_ok=True)
                                content_path = json_dir / f"{prefix}_{rel_path.name.replace('/', '_')}"
                                shutil.copy2(src_file, content_path)
                                f.write(f"  → 已复制到: json_metadata/{content_path.name}\n")
                                
                                # 解析 JSON 文件，提取引用的文件路径并复制
                                try:
                                    import json
                                    with open(src_file, 'r', encoding='utf-8') as jf:
                                        json_data = json.load(jf)
                                    
                                    # 检查是否有 child_paths
                                    if isinstance(json_data, dict) and 'child_paths' in json_data:
                                        child_paths = json_data['child_paths']
                                        if isinstance(child_paths, dict):
                                            # 创建引用的文件目录
                                            referenced_dir = json_dir / "referenced_files"
                                            referenced_dir.mkdir(exist_ok=True)
                                            
                                            referenced_count = 0
                                            for key, ref_path in child_paths.items():
                                                if isinstance(ref_path, str):
                                                    ref_file = Path(ref_path)
                                                    if ref_file.exists():
                                                        # 生成目标文件名（使用 key 作为文件名）
                                                        ref_dst_file = referenced_dir / f"{prefix}_{key}"
                                                        try:
                                                            shutil.copy2(ref_file, ref_dst_file)
                                                            referenced_count += 1
                                                            # 只在前几个时写入详细信息
                                                            if referenced_count <= 3:
                                                                f.write(f"    → 引用文件已复制: {key} -> referenced_files/{ref_dst_file.name}\n")
                                                        except Exception as e:
                                                            if referenced_count <= 3:
                                                                f.write(f"    → 引用文件复制失败: {key} ({e})\n")
                                            
                                            if referenced_count > 0:
                                                f.write(f"    → 共复制 {referenced_count} 个引用文件到 referenced_files/\n")
                                except Exception as e:
                                    # JSON 解析失败不影响主流程
                                    pass
                                    
                            except Exception as e:
                                f.write(f"  → 复制失败: {e}\n")
                    if len(json_files) > 10:
                        f.write(f"  ... 还有 {len(json_files) - 10} 个JSON文件\n")
                
                # 保存.best_config文件（自动调优配置）
                if best_config_files:
                    f.write(f"\n自动调优配置文件（.best_config）:\n")
                    f.write("-" * 80 + "\n")
                    config_count = 0
                    for src_file in sorted(best_config_files)[:10]:  # 限制前10个
                        rel_path = src_file.relative_to(inductor_tmp_dir)
                        f.write(f"{rel_path}\n")
                        file_count += 1
                        config_count += 1
                        
                        # 复制前5个配置文件
                        if config_count <= 5:
                            try:
                                config_dir = save_dir / "autotune_configs"
                                config_dir.mkdir(parents=True, exist_ok=True)
                                content_path = config_dir / f"{prefix}_{rel_path.name.replace('/', '_')}"
                                shutil.copy2(src_file, content_path)
                                f.write(f"  → 已复制到: autotune_configs/{content_path.name}\n")
                            except Exception as e:
                                f.write(f"  → 复制失败: {e}\n")
                    if len(best_config_files) > 10:
                        f.write(f"  ... 还有 {len(best_config_files) - 10} 个配置文件\n")
                
                # 保存CUBIN文件信息
                if cubin_files:
                    f.write(f"\nCUBIN文件（CUDA二进制）:\n")
                    f.write("-" * 80 + "\n")
                    for src_file in sorted(cubin_files)[:10]:  # 限制前10个
                        rel_path = src_file.relative_to(inductor_tmp_dir)
                        f.write(f"{rel_path}\n")
                        file_count += 1
                    if len(cubin_files) > 10:
                        f.write(f"  ... 还有 {len(cubin_files) - 10} 个CUBIN文件\n")
                    f.write(f"  💡 提示：可以使用 cuobjdump 从 CUBIN 文件提取 SASS 汇编\n")
                
                # 保存其他文件
                if other_files:
                    f.write(f"\n其他文件:\n")
                    f.write("-" * 80 + "\n")
                    for src_file in sorted(other_files)[:20]:  # 限制前20个
                        rel_path = src_file.relative_to(inductor_tmp_dir)
                        f.write(f"{rel_path}\n")
                        file_count += 1
                
                f.write(f"\n总计: {file_count} 个文件\n")
                f.write(f"  - Python文件: {len(py_files)} 个（已复制 {copied_count} 个）\n")
                f.write(f"  - JSON文件: {len(json_files)} 个（kernel元数据）\n")
                f.write(f"  - 自动调优配置: {len(best_config_files)} 个\n")
                f.write(f"  - CUBIN文件: {len(cubin_files)} 个（CUDA二进制）\n")
                f.write(f"  - 其他文件: {len(other_files)} 个\n")
                
                if file_count == 0:
                    f.write("\n⚠️  未找到任何文件，可能Inductor尚未生成输出\n")
                    f.write("💡 提示：确保模型已实际运行并触发编译\n")
                else:
                    f.write(f"\n💡 提示：Inductor文件保存在 {inductor_tmp_dir}\n")
                    f.write(f"💡 提示：前{copied_count}个Python文件内容已复制到输出目录\n")
                    f.write(f"💡 提示：JSON文件包含kernel的元数据（配置、参数等）\n")
                    f.write(f"💡 提示：.best_config文件包含自动调优的最佳配置\n")
            print(f"  ✅ 文件列表已保存到: {file_list_path} (共 {file_count} 个文件, 已复制 {copied_count} 个)")
            
            # 提取底层IR（可选功能，如果模块不存在则跳过）
            if extract_low_level_ir:
                try:
                    # 尝试导入底层IR提取模块（如果存在）
                    try:
                        from extract_low_level_ir import extract_all_low_level_ir, save_ir_comparison_table
                    except ImportError:
                        # 如果当前目录没有，尝试从父目录导入
                        import sys
                        from pathlib import Path
                        parent_dir = Path(__file__).parent.parent
                        if str(parent_dir) not in sys.path:
                            sys.path.insert(0, str(parent_dir))
                        from experiments.extract_low_level_ir import extract_all_low_level_ir, save_ir_comparison_table
                    
                    low_level_dir = save_dir.parent / "low_level_ir"
                    low_level_results = extract_all_low_level_ir(
                        inductor_tmp_dir,
                        low_level_dir,
                        triton_kernel=None,  # 可以从Inductor输出中获取
                        prefix=prefix
                    )
                    save_ir_comparison_table(low_level_dir, low_level_results)
                except ImportError:
                    print("  ⚠️  无法导入底层IR提取模块（这是可选的，不影响主要功能）")
                except Exception as e:
                    print(f"  ⚠️  提取底层IR失败: {e}（这是可选的，不影响主要功能）")
        else:
            print(f"  ⚠️  未找到 Inductor 输出目录")
        
    except Exception as e:
        print(f"  ❌ Inductor 编译失败: {e}")
    finally:
        # 恢复环境变量
        if original_torch_logs:
            os.environ["TORCH_LOGS"] = original_torch_logs
        elif "TORCH_LOGS" in os.environ:
            del os.environ["TORCH_LOGS"]


def benchmark_performance(model, example_inputs: Tuple, 
                         num_runs: int = 100, warmup: int = 10) -> Dict[str, float]:
    """性能基准测试
    
    Args:
        model: 可以是 nn.Module 或可调用函数
        example_inputs: 输入参数元组
        num_runs: 测试运行次数
        warmup: 预热次数
    """
    # 如果是 nn.Module，设置为 eval 模式
    if isinstance(model, nn.Module):
        model.eval()
    
    # 尝试从模型参数获取设备，如果没有参数则从输入张量获取
    device = torch.device('cpu')
    if isinstance(model, nn.Module):
        try:
            device = next(model.parameters()).device
        except StopIteration:
            # 模型没有参数，从输入张量获取设备
            if example_inputs and len(example_inputs) > 0:
                device = example_inputs[0].device if isinstance(example_inputs[0], torch.Tensor) else torch.device('cpu')
    else:
        # 函数类型，从输入张量获取设备
        if example_inputs and len(example_inputs) > 0:
            device = example_inputs[0].device if isinstance(example_inputs[0], torch.Tensor) else torch.device('cpu')
    
    # 预热
    with torch.no_grad():
        for _ in range(warmup):
            _ = model(*example_inputs)
    
    # 同步
    if device.type == 'cuda':
        torch.cuda.synchronize()
    
    # 测试
    start = time.time()
    with torch.no_grad():
        for _ in range(num_runs):
            _ = model(*example_inputs)
    
    if device.type == 'cuda':
        torch.cuda.synchronize()
    
    elapsed = (time.time() - start) / num_runs
    return {"avg_time_ms": elapsed * 1000, "throughput": num_runs / (time.time() - start)}


def save_experiment_summary(output_dir: Path, experiment_name: str, 
                           results: Dict[str, Any]):
    """保存实验总结"""
    # 确保目录存在
    output_dir.mkdir(parents=True, exist_ok=True)
    
    summary_path = output_dir / "summary.json"
    summary = {
        "experiment": experiment_name,
        "results": results,
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S")
    }
    
    with open(summary_path, 'w', encoding='utf-8') as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    
    print(f"  ✅ 实验总结已保存到: {summary_path}")

