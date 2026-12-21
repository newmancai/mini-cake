"""Opt in only for an isolated SGLang worker tree. No package files are modified."""
import os
if os.environ.get("MC_SGL_POST"):
    import importlib.machinery
    import sys

    class MhcFinder:
        def find_spec(self, fullname, path=None, target=None):
            if fullname!="sglang.kernels.ops.layernorm.mhc":
                return None
            spec=importlib.machinery.PathFinder.find_spec(fullname,path)
            if spec and isinstance(spec.loader,importlib.machinery.SourceFileLoader):
                execute=spec.loader.exec_module

                def run(module):
                    execute(module)
                    from minicake_sgl.adapter import install
                    install(module)
                spec.loader.exec_module=run
            return spec

    sys.meta_path.insert(0,MhcFinder())
