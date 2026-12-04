"""Print runnable Bash for one paper experiment; never start a job on import or invocation."""
import argparse
import configparser
import hashlib
import json
import shlex
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SUPPORT = ROOT / "training/support"
MAPS = ("Random Fourier Features", "Random Projections", "Nystrom")


def read(path):
    return json.loads(path.read_text())


def emit(*args):
    print(shlex.join([str(x) for x in args]))


def record_command(argv, source, sha=None):
    """Keep all experimental flags; replace just the executable and script paths."""
    i = next(i for i, s in enumerate(argv) if Path(s).name == source.name)
    if not source.is_file() or (sha and hashlib.sha256(source.read_bytes()).hexdigest() != sha):
        raise ValueError(f"Missing or mismatched source: {source}")
    return [sys.executable, *argv[1:i], source, *argv[i+1:]]


def job_key(argv):
    return argv[argv.index("--algo_type")+1] + "-" + argv[argv.index("--loss_type")+1]


def records(work, home, syn):
    if syn:
        manifest = read(home/"manifest.json")
        jobs = {}
        for argv in manifest["commands"]:
            src = home/"source"/Path(argv[2]).name
            key = "parameters" if src.name == "parameter_generation.py" else job_key(argv)
            jobs[key] = record_command(argv, src, manifest["code_sha256"][src.name])
        return jobs
    ev = ROOT/"real/evidence"/work
    completed = read(ev/"state.json")["completed"]
    entries = [(v, False) for v in completed.values()]
    entries.extend((read(p), False) for p in sorted((ev/"parallel").glob("*/complete.json")))
    incumbent = ev/"parallel/incumbent.json"
    if incumbent.exists():
        entries.append((read(incumbent), False))
    recovery = ev/"ridge_nystrom_recovery_20261121/complete.json"
    if recovery.exists():
        entries.append((read(recovery), True))
    jobs = {}
    for v, rec in entries:
        argv = v.get("argv")
        if not argv or v.get("rc", 0) != 0:
            continue
        if Path(argv[2]).name == "parameter_generation.py":
            jobs["parameters"] = record_command(argv, ROOT/"training/frozen/parameter_generation.py")
        else:
            src = (home/"ridge_nystrom_recovery_20261121" if rec else home)/"DP_kernel_learning_pytorch.py"
            key = job_key(argv) + ("-recovery" if rec else "")
            jobs[key] = record_command(argv, src, v.get("trainer_hash"))
    # The original shard driver copied the incumbent argv and changed only these
    # two flags (parallel_tail.py, execute). Preserve the failed attempt's identity.
    failed = ev/"parallel/Closed_Form-MSE/failed.json"
    if recovery.exists() and failed.exists():
        base = read(incumbent)
        argv = base["argv"].copy()
        argv[argv.index("--algo_type")+1] = "Closed_Form"
        argv[argv.index("--loss_type")+1] = "MSE"
        jobs["Closed_Form-MSE-original"] = record_command(
            argv, home/"DP_kernel_learning_pytorch.py", base["trainer_hash"])
    return jobs


def main():
    homes = {p.name: p for p in (ROOT/"real/inputs").iterdir() if p.is_dir()}
    homes.update({"synthetic_"+p.name: p for p in (ROOT/"synthetic").glob("exp[0-9]*") if p.is_dir()})
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("work", choices=sorted(homes))
    cli.add_argument("stage", choices=["init", "data", "maps", "parameters", "jobs", "learn"])
    cli.add_argument("job", nargs="?", help="learn only: choose a key printed by jobs")
    cli.add_argument("--saved", action="store_true", help="synthetic data stage only: use archived observations")
    a = cli.parse_args()
    syn = a.work.startswith("synthetic_")
    if a.saved and (not syn or a.stage != "data"):
        cli.error("--saved is only valid for synthetic data")
    if bool(a.job) != (a.stage == "learn"):
        cli.error("learn requires one job name; other stages take none")
    n = int(a.work.split("exp")[-1]); exp = f"Experiment_{n}"
    home = homes[a.work]; src = home/"source" if syn else SUPPORT
    ref = home/exp
    c = configparser.ConfigParser()
    with (ref/"experiment_settings.ini").open() as f:
        c.read_file(f)
    g = c["General"]; name = g["data_type"]
    if a.stage == "jobs":
        print("\n".join(sorted(k for k in records(a.work,home,syn) if k != "parameters")))
        return
    # A fresh scratch working directory per variant; important for overlapping exp IDs.
    print("set -eu")
    if a.stage == "init":
        print('test -z "$(ls -A .)" || { echo "Use an empty scratch directory" >&2; exit 2; }')
        args = ["--exp_num",n,"--data_type",name]
        for key in ("epsilon_list","delta","kernel_type","kernel_bandwidth_list","max_feature_num"):
            args.extend(["--"+key,g[key]])
        if syn:
            s = c["Synthetic_Data"]; args.extend(["--sample_size",s["train_sample_size"]])
            for key in ("number_of_features","number_of_coefficients","noise_level","random_seed"):
                args.extend(["--"+key,s[key]])
        emit(sys.executable,SUPPORT/"experiments_generation.py",*args)
        emit("test","-s",f"{exp}/experiment_settings.ini")
        print(f"echo {shlex.quote(a.work)} > .paper-work")
        return
    print(f'test "$(cat .paper-work)" = {shlex.quote(a.work)} || {{ echo "Wrong scratch directory" >&2; exit 2; }}')
    if a.stage == "data":
        if syn:
            emit("test","!","-e",f"{exp}/generated_data")
            if a.saved:
                emit("cp","-R",ref/"generated_data",exp+"/")
                emit("cp",ref/"experiment_settings.ini",f"{exp}/experiment_settings.ini")
                emit("cp",ref/"experiment_setting.npz",f"{exp}/experiment_setting.npz")
            else:
                emit(sys.executable,src/"synthetic_data_generation.py","--exp",n,"--num",10)
            emit("test","-s",f"{exp}/generated_data/generated_data.npy")
        else:
            emit("test","!","-e",f"{name}/data_to_use.npy")
            emit(sys.executable,"-c","import sys; sys.path.insert(0,sys.argv[1]); "
                 "from data_preprocessing import dataset_preprocessing; "
                 "dataset_preprocessing(int(sys.argv[2]),sys.argv[3])",SUPPORT,n,name)
            emit("test","-s",f"{name}/data_to_use.npy")
    elif a.stage == "maps":
        emit("test","-s",f"{exp}/generated_data/generated_data.npy" if syn else f"{name}/data_to_use.npy")
        emit("test","!","-e",f"{exp}/feature_maps")
        for m, filename in zip(MAPS,("Random Fourier Features.npy","Random Projections.npy","Nystrom.npz")):
            emit(sys.executable,"-u",src/"feature_map_generation.py","--exp_num",n,"--feature_map_type",m,
                 "--loading_data_type","numpy","--random_seed",153,"--threshold_list","0.01,0.05,0.1,0.5")
            emit("test","-s",f"{exp}/feature_maps/{filename}")
    elif a.stage == "parameters":
        emit("test","!","-e",f"{exp}/parameter_generation")
        emit(*records(a.work,home,syn)["parameters"])
        for fname in ("parameters.npz","noise_level.npz","sensitivity.npz","parameter_info.ini"):
            emit("test","-s",f"{exp}/parameter_generation/{fname}")
        for family in ("RFF","RP","Nystrom"):
            emit("test","-d",f"{exp}/feature_maps/{family}.zarr")
    else:
        jobs = records(a.work,home,syn)
        if a.job not in jobs or a.job == "parameters":
            cli.error(f"unknown learning command: {a.job}; see jobs and README")
        if a.job.endswith("-original"):
            print("# Historical partial run: saved RFF and RP before Nyström failed. See README.")
        emit("test","-s",f"{exp}/parameter_generation/parameters.npz")
        emit("mkdir","-p",f"{exp}/Results")
        emit(*jobs[a.job])


if __name__ == "__main__":
    main()
