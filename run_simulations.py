import argparse
import random
import multiprocessing
import json
import tqdm
from simulator_sharded import ConversationSimulatorSharded
from simulator_full import ConversationSimulatorFull
from concurrent.futures import ThreadPoolExecutor
from utils_log import get_run_counts
from collections import Counter
import model_backend  # get_model_signature

def run_simulation(todo):
    dataset_fn = todo["dataset_fn"]
    try:
        assistant_temp = todo.get("assistant_temperature", 1.0)
        user_temp = todo.get("user_temperature", 1.0)
        seed = todo.get("seed", None)

        n_samples = todo.get("n_samples", 1)

        if todo["conv_type"].startswith("full"):
            conversation_simulator = ConversationSimulatorFull(todo["sample"], assistant_model=todo["assistant_model"], system_model=todo["system_model"], temperature=assistant_temp, dataset_fn=dataset_fn, log_folder=args.log_folder, seed=seed, n_samples=n_samples)
        elif todo["conv_type"].startswith("concat"):
            conversation_simulator = ConversationSimulatorFull(todo["sample"], assistant_model=todo["assistant_model"], system_model=todo["system_model"], run_concat=True, temperature=assistant_temp, dataset_fn=dataset_fn, log_folder=args.log_folder, seed=seed, n_samples=n_samples)
        elif todo["conv_type"].startswith("sharded"):
            conversation_simulator = ConversationSimulatorSharded(todo["sample"], assistant_model=todo["assistant_model"], system_model=todo["system_model"], user_model=todo["user_model"], assistant_temperature=assistant_temp, user_temperature=user_temp, dataset_fn=dataset_fn, log_folder=args.log_folder, seed=seed)
        conversation_simulator.run(verbose=args.verbose)

    except Exception as e:
        import traceback
        error_msg = traceback.format_exc()
        tqdm.tqdm.write(f"\033[91m [Error on {todo['sample']['task_id']}; {todo['assistant_model']}; {todo['conv_type']}]:\n{error_msg}\033[0m")


if __name__ == '__main__':
    multiprocessing.freeze_support()
    parser = argparse.ArgumentParser()

    parser.add_argument("--dataset_file", type=str, default="data/sharded_instructions_600.json", help="Dataset file to use")

    parser.add_argument("--N_full_runs", type=int, default=0, help="Number of full runs per model")
    parser.add_argument("--N_concat_runs", type=int, default=0, help="Number of concat runs per model")
    parser.add_argument("--N_sharded_runs", type=int, default=0, help="Number of sharded runs per model")
    parser.add_argument("--models", nargs="+", default=["llama-3.1"], # `, "gpt-4o"`
                        help="List of models to run experiments with")
    parser.add_argument("--tasks", nargs="+", default=["math"], help="Tasks to run experiments with")
    parser.add_argument("--system_model", type=str, default="gpt-4o-mini", help="System model to use")
    parser.add_argument("--user_model", type=str, default="gpt-4o-mini", help="User model to use")
    parser.add_argument("--N_workers", type=int, default=1, help="Number of workers to run experiments with")
    parser.add_argument("--log_folder", type=str, default="logs", help="Log folder to use")
    parser.add_argument("--verbose", action="store_true", help="Print verbose output")

    parser.add_argument("--assistant_temperature", type=float, default=1.0, help="Temperature to use for assistant models")
    parser.add_argument("--user_temperature", type=float, default=1.0, help="Temperature to use for user models")
    parser.add_argument("--seed", type=int, default=42, help="Set seed for reproducibility.")
    parser.add_argument("--resume", action="store_true", help="Resume from existing logs.")

    args = parser.parse_args()

    model_signatures = []
    for model in args.models:
        model_signatures.append(model_backend.get_model_signature(model))
    args.models = model_signatures

    # windows fix dataset_file to be unix format
    dataset_fn = args.dataset_file
    if args.dataset_file.startswith(".\\"):
        dataset_fn = args.dataset_file[2:]
    dataset_fn = dataset_fn.replace("\\", "/")

    with open(dataset_fn, "r") as f:
        samples = json.load(f)

    samples = [d for d in samples if d["task"] in args.tasks]

    print(f"Loaded {len(samples)} samples")
    random.shuffle(samples)
    all_todos = []

    sharded_extra = f"-at{args.assistant_temperature}-ut{args.user_temperature}" if args.assistant_temperature != 1.0 or args.user_temperature != 1.0 else ""
    st_extra = f"-t{args.assistant_temperature}" if args.assistant_temperature != 1.0 else ""
    sharded_ct, full_ct, concat_ct = f"sharded{sharded_extra}", f"full{st_extra}", f"concat{st_extra}"

    all_tasks = list(set([sample["task"] for sample in samples]))
    for assistant_model in args.models:
        sharded_run_counts, full_run_counts, concat_run_counts = Counter(), Counter(), Counter()

        # Only check existing logs if resuming
        if args.resume:
            for task in all_tasks:
                sharded_run_counts.update(get_run_counts(sharded_ct, task, assistant_model, dataset_fn, log_folder=args.log_folder))
                full_run_counts.update(get_run_counts(full_ct, task, assistant_model, dataset_fn, log_folder=args.log_folder))
                concat_run_counts.update(get_run_counts(concat_ct, task, assistant_model, dataset_fn, log_folder=args.log_folder))
            print(f"[RESUME MODE] Analyzing existing logs...")
            print(f"Sharded run counts: {sharded_run_counts}")
            print(f"Full run counts: {full_run_counts}")
            print(f"Concat run counts: {concat_run_counts}")
        else:
            print(f"[FRESH RUN MODE] Starting fresh runs without checking existing logs")

        # Helper: emit one batched todo per task for single-turn variants. With seed
        # fixed, calling generate() N times returns N identical strings, so we
        # collapse to one todo and let the simulator do num_return_sequences=N.
        def _full_batched_todo(conv_type, n_remaining, extra=None):
            if n_remaining <= 0:
                return []
            t = {"sample": sample, "assistant_model": assistant_model,
                 "conv_type": conv_type, "system_model": args.system_model,
                 "dataset_fn": dataset_fn, "n_samples": n_remaining}
            if extra:
                t.update(extra)
            return [t]

        # Helper: for sharded variants we keep N todos per task (each is an
        # independent multi-turn conversation), but assign a distinct seed per
        # todo so the seeded user-agent + assistant don't collapse all N runs
        # to the same trajectory.
        def _sharded_seeded_todos(conv_type, n_remaining, base, extra=None):
            todos = []
            for i in range(n_remaining):
                t = {"sample": sample, "assistant_model": assistant_model,
                     "conv_type": conv_type, "system_model": args.system_model,
                     "user_model": args.user_model, "dataset_fn": dataset_fn}
                if base is not None:
                    t["seed"] = base + i
                if extra:
                    t.update(extra)
                todos.append(t)
            return todos

        for sample in samples:
            all_todos += _full_batched_todo(full_ct, args.N_full_runs - full_run_counts[sample["task_id"]])
            all_todos += _full_batched_todo(concat_ct, args.N_concat_runs - concat_run_counts[sample["task_id"]])
            all_todos += _sharded_seeded_todos(sharded_ct, args.N_sharded_runs - sharded_run_counts[sample["task_id"]], args.seed)

    if args.assistant_temperature != 1.0 or args.user_temperature != 1.0:
        # update todos with temperature
        for todo in all_todos:
            todo["assistant_temperature"] = args.assistant_temperature
            todo["user_temperature"] = args.user_temperature

    # Add seed if provided. Don't overwrite todos that already have a seed
    # (sharded variants assign per-todo offsets so the seeded user-agent and
    # assistant don't collapse all N runs to one trajectory).
    if args.seed is not None:
        for todo in all_todos:
            if "seed" not in todo:
                todo["seed"] = args.seed

    random.shuffle(all_todos)

    print(f"Running {len(all_todos)} conversations")
    print(Counter([todo["assistant_model"] for todo in all_todos]))
    print(Counter([todo["conv_type"] for todo in all_todos]))

    with ThreadPoolExecutor(max_workers=args.N_workers) as executor:
        list(tqdm.tqdm(executor.map(run_simulation, all_todos), total=len(all_todos)))
