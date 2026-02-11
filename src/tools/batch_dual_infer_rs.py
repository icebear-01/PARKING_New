import argparse
import csv
import json
import os
import subprocess
import sys
import time


_TOOLS_DIR = os.path.abspath(os.path.dirname(__file__))
_SRC_ROOT = os.path.abspath(os.path.join(_TOOLS_DIR, ".."))
_REPO_ROOT = os.path.abspath(os.path.join(_SRC_ROOT, ".."))


def parse_levels(text):
    levels = []
    for token in text.split(","):
        value = token.strip()
        if not value:
            continue
        key = value.lower()
        if key == "normal":
            levels.append("Normal")
        elif key == "complex":
            levels.append("Complex")
        elif key == "extrem":
            levels.append("Extrem")
        else:
            raise ValueError("Unsupported level: %s" % value)
    if not levels:
        raise ValueError("No valid levels found.")
    return levels


def ensure_file(path):
    if not os.path.isfile(path):
        raise FileNotFoundError(path)


def read_success(json_path):
    with open(json_path, "r") as f:
        payload = json.load(f)
    meta = payload.get("meta", {})
    return bool(meta.get("success", False)), meta


def run_one(cmd):
    result = subprocess.run(cmd, capture_output=True, text=True)
    return result.returncode, result.stdout, result.stderr


def build_dual_cmd(args, dual_script, out_ckpt, in_ckpt, level, output_json, output_png):
    cmd = [
        sys.executable,
        dual_script,
        out_ckpt,
        in_ckpt,
        "--algo_out",
        args.algo_out,
        "--algo_in",
        args.algo_in,
        "--img_ckpt",
        args.img_ckpt,
        "--level",
        level,
        "--max_steps_out",
        str(args.max_steps_out),
        "--max_steps_in",
        str(args.max_steps_in),
        "--out_iou_threshold",
        str(args.out_iou_threshold),
        "--rs_check_interval",
        str(args.rs_check_interval),
        "--rs_max_dist",
        str(args.rs_max_dist),
        "--rs_nearest_k",
        str(args.rs_nearest_k),
        "--output",
        output_json,
    ]
    if args.case_id is not None:
        cmd.extend(["--case_id", str(args.case_id)])
    if args.post_proc_action:
        cmd.append("--post_proc_action")
    if args.plot:
        cmd.extend(["--plot", "--plot_smooth", str(args.plot_smooth), "--plot_path", output_png])
    return cmd


def write_summary(out_dir, rows):
    csv_path = os.path.join(out_dir, "summary.csv")
    with open(csv_path, "w", newline="") as f_csv:
        writer = csv.DictWriter(
            f_csv,
            fieldnames=[
                "level",
                "success",
                "total",
                "success_rate",
                "avg_steps_total",
                "avg_steps_out",
                "avg_steps_in",
                "output_dir",
                "elapsed_sec",
                "errors",
            ],
        )
        writer.writeheader()
        for row in rows:
            writer.writerow(row)

    txt_path = os.path.join(out_dir, "summary.txt")
    with open(txt_path, "w") as f_txt:
        f_txt.write("level\tsuccess/total\tsuccess_rate\tavg_steps_total\tavg_steps_out\tavg_steps_in\n")
        for row in rows:
            f_txt.write(
                "%s\t%s/%s\t%.4f\t%.2f\t%.2f\t%.2f\n"
                % (
                    row["level"],
                    row["success"],
                    row["total"],
                    row["success_rate"],
                    row["avg_steps_total"],
                    row["avg_steps_out"],
                    row["avg_steps_in"],
                )
            )

    json_path = os.path.join(out_dir, "summary.json")
    with open(json_path, "w") as f_json:
        json.dump(rows, f_json, indent=2)

    return csv_path, txt_path, json_path


def safe_mean(values):
    if not values:
        return 0.0
    return float(sum(values)) / float(len(values))


def main():
    parser = argparse.ArgumentParser(
        description="Batch evaluate dual_infer_rs across multiple levels and summarize success rates."
    )
    parser.add_argument("park_out_ckpt", type=str, help="Checkpoint for park-out model")
    parser.add_argument("park_in_ckpt", type=str, help="Checkpoint for park-in model")
    parser.add_argument("--algo_out", type=str, default="ppo", choices=["ppo", "sac"])
    parser.add_argument("--algo_in", type=str, default="ppo", choices=["ppo", "sac"])
    parser.add_argument("--img_ckpt", type=str, default=os.path.join(_SRC_ROOT, "model", "ckpt", "autoencoder.pt"))
    parser.add_argument("--levels", type=str, default="Normal,Complex,Extrem")
    parser.add_argument("--episodes", type=int, default=1000)
    parser.add_argument("--case_id", type=int, default=None)
    parser.add_argument("--max_steps_out", type=int, default=100)
    parser.add_argument("--max_steps_in", type=int, default=120)
    parser.add_argument("--out_iou_threshold", type=float, default=0.15)
    parser.add_argument("--post_proc_action", action="store_true", default=True)
    parser.add_argument("--no_post_proc_action", action="store_false", dest="post_proc_action")
    parser.add_argument("--rs_check_interval", type=int, default=1)
    parser.add_argument("--rs_max_dist", type=float, default=10.0)
    parser.add_argument("--rs_nearest_k", type=int, default=8)
    parser.add_argument("--plot", action="store_true", help="save per-run plot png")
    parser.add_argument("--plot_smooth", type=float, default=0.2)
    parser.add_argument("--print_every", type=int, default=20, help="print progress every N runs")
    parser.add_argument("--out_dir", type=str, default=None)
    parser.add_argument("--continue_on_error", action="store_true")
    args = parser.parse_args()

    if args.episodes <= 0:
        raise ValueError("--episodes must be > 0")
    if args.print_every <= 0:
        raise ValueError("--print_every must be > 0")

    levels = parse_levels(args.levels)
    dual_script = os.path.join(_TOOLS_DIR, "dual_infer_rs.py")

    park_out_ckpt = os.path.abspath(args.park_out_ckpt)
    park_in_ckpt = os.path.abspath(args.park_in_ckpt)
    img_ckpt = os.path.abspath(args.img_ckpt)
    ensure_file(dual_script)
    ensure_file(park_out_ckpt)
    ensure_file(park_in_ckpt)
    ensure_file(img_ckpt)

    timestamp = time.strftime("%Y%m%d_%H%M%S", time.localtime())
    if args.out_dir is None:
        out_dir = os.path.join(_REPO_ROOT, "log", "infer_dual_batch", "batch_%s" % timestamp)
    else:
        out_dir = os.path.abspath(args.out_dir)
    os.makedirs(out_dir, exist_ok=True)

    cfg_path = os.path.join(out_dir, "run_config.json")
    with open(cfg_path, "w") as f_cfg:
        json.dump(
            {
                "park_out_ckpt": park_out_ckpt,
                "park_in_ckpt": park_in_ckpt,
                "algo_out": args.algo_out,
                "algo_in": args.algo_in,
                "img_ckpt": img_ckpt,
                "levels": levels,
                "episodes": args.episodes,
                "case_id": args.case_id,
                "max_steps_out": args.max_steps_out,
                "max_steps_in": args.max_steps_in,
                "out_iou_threshold": args.out_iou_threshold,
                "post_proc_action": args.post_proc_action,
                "rs_check_interval": args.rs_check_interval,
                "rs_max_dist": args.rs_max_dist,
                "rs_nearest_k": args.rs_nearest_k,
                "plot": args.plot,
                "plot_smooth": args.plot_smooth,
                "print_every": args.print_every,
                "continue_on_error": args.continue_on_error,
                "created_at": timestamp,
            },
            f_cfg,
            indent=2,
        )

    summary_rows = []
    total_start = time.time()

    for level in levels:
        level_dir = os.path.join(out_dir, level.lower())
        os.makedirs(level_dir, exist_ok=True)

        success_count = 0
        done_count = 0
        steps_total_list = []
        steps_out_list = []
        steps_in_list = []
        errors = []
        level_start = time.time()

        for run_idx in range(1, args.episodes + 1):
            out_json = os.path.join(level_dir, "run_%04d.json" % run_idx)
            out_png = os.path.join(level_dir, "run_%04d.png" % run_idx)
            cmd = build_dual_cmd(
                args=args,
                dual_script=dual_script,
                out_ckpt=park_out_ckpt,
                in_ckpt=park_in_ckpt,
                level=level,
                output_json=out_json,
                output_png=out_png,
            )
            code, stdout, stderr = run_one(cmd)
            if code != 0:
                err_msg = "run %s failed (code=%s)" % (run_idx, code)
                errors.append(
                    {
                        "run_idx": run_idx,
                        "code": code,
                        "stderr_tail": "\n".join(stderr.splitlines()[-20:]),
                        "stdout_tail": "\n".join(stdout.splitlines()[-20:]),
                    }
                )
                print("[%s] %s" % (level, err_msg))
                if not args.continue_on_error:
                    raise RuntimeError(err_msg)
                continue

            if not os.path.isfile(out_json):
                err_msg = "run %s missing output json: %s" % (run_idx, out_json)
                errors.append({"run_idx": run_idx, "code": -1, "stderr_tail": err_msg, "stdout_tail": ""})
                print("[%s] %s" % (level, err_msg))
                if not args.continue_on_error:
                    raise RuntimeError(err_msg)
                continue

            success, meta = read_success(out_json)
            done_count += 1
            success_count += 1 if success else 0
            steps_total_list.append(float(meta.get("steps_total", 0)))
            steps_out_list.append(float(meta.get("steps_out", 0)))
            steps_in_list.append(float(meta.get("steps_in", 0)))

            if run_idx == 1 or run_idx % args.print_every == 0 or run_idx == args.episodes:
                cur_rate = (float(success_count) / float(done_count)) if done_count else 0.0
                print(
                    "[%s] %d/%d  success=%d  rate=%.4f"
                    % (level, run_idx, args.episodes, success_count, cur_rate)
                )

        level_elapsed = time.time() - level_start
        rate = (float(success_count) / float(done_count)) if done_count else 0.0

        if errors:
            err_path = os.path.join(level_dir, "errors.json")
            with open(err_path, "w") as f_err:
                json.dump(errors, f_err, indent=2)

        row = {
            "level": level,
            "success": success_count,
            "total": done_count,
            "success_rate": rate,
            "avg_steps_total": safe_mean(steps_total_list),
            "avg_steps_out": safe_mean(steps_out_list),
            "avg_steps_in": safe_mean(steps_in_list),
            "output_dir": level_dir,
            "elapsed_sec": level_elapsed,
            "errors": len(errors),
        }
        summary_rows.append(row)

        print(
            "[%s] done: success=%d/%d rate=%.4f elapsed=%.1fs errors=%d"
            % (level, success_count, done_count, rate, level_elapsed, len(errors))
        )

        level_summary_path = os.path.join(level_dir, "summary.txt")
        with open(level_summary_path, "w") as f_level:
            f_level.write("level=%s\n" % level)
            f_level.write("success=%s\n" % success_count)
            f_level.write("total=%s\n" % done_count)
            f_level.write("success_rate=%.6f\n" % rate)
            f_level.write("avg_steps_total=%.6f\n" % safe_mean(steps_total_list))
            f_level.write("avg_steps_out=%.6f\n" % safe_mean(steps_out_list))
            f_level.write("avg_steps_in=%.6f\n" % safe_mean(steps_in_list))
            f_level.write("elapsed_sec=%.3f\n" % level_elapsed)
            f_level.write("errors=%s\n" % len(errors))

    total_elapsed = time.time() - total_start
    csv_path, txt_path, json_path = write_summary(out_dir, summary_rows)

    print("\n=== Batch Summary ===")
    for row in summary_rows:
        print(
            "%s: %d/%d = %.4f (avg_total=%.2f, avg_out=%.2f, avg_in=%.2f, errors=%d)"
            % (
                row["level"],
                row["success"],
                row["total"],
                row["success_rate"],
                row["avg_steps_total"],
                row["avg_steps_out"],
                row["avg_steps_in"],
                row["errors"],
            )
        )
    print("elapsed_sec: %.1f" % total_elapsed)
    print("saved:", csv_path)
    print("saved:", txt_path)
    print("saved:", json_path)


if __name__ == "__main__":
    main()
