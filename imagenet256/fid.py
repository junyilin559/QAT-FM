"""Evaluate ImageNet-256 FID with OpenAI's guided-diffusion evaluator."""

import argparse
import json
from pathlib import Path

import numpy as np


def compute_fid(samples, reference, batch_size):
    import tensorflow.compat.v1 as tf
    from evaluator import Evaluator, FIDStatistics, open_npz_array
    from tqdm import tqdm

    tf.disable_eager_execution()
    with np.load(reference) as stats:
        ref = FIDStatistics(stats["mu"], stats["sigma"])
    with tf.Session() as session:
        evaluator = Evaluator(session)
        features = []
        with open_npz_array(str(samples), "arr_0") as reader:
            for batch in tqdm(reader.read_batches(batch_size)):
                pool = session.run(
                    evaluator.pool_features, {evaluator.image_input: batch.astype(np.float32)}
                )
                features.append(pool.reshape(len(batch), -1))
        generated = evaluator.compute_statistics(np.concatenate(features))
    return float(generated.frechet_distance(ref))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--samples", type=Path, required=True)
    p.add_argument("--reference", type=Path, default=Path("data/VIRTUAL_imagenet256_labeled.npz"))
    p.add_argument("--batch-size", type=int, default=64)
    args = p.parse_args()
    fid = compute_fid(args.samples, args.reference, args.batch_size)
    result = json.dumps({"fid": fid}, indent=2, allow_nan=False)
    args.samples.with_suffix(".json").write_text(result + "\n")
    print(result)


if __name__ == "__main__":
    main()
