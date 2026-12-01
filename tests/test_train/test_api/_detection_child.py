"""The child process of ``test_detection_resume.py``: one real ``object_detection`` fit a parent can SIGKILL.

Run as ``python _detection_child.py '<json>'`` on the CPU, in the marker protocol of ``_resume_protocol.py`` (the trace, the ``Recorder`` and the ``Stopper`` the
stream tasks' children share, and the parent side). The JSON holds ``mapping`` (the request: the world's COCO root and cache are paths under the parent's
``tmp_path``), ``stop_at`` (``[epoch, done]``: print ``@@AT`` and sleep when ``done`` batches of ``epoch`` have finished), ``trace`` (a file the child appends
JSON lines to, flushed at once, so a SIGKILL leaves exactly what ran), ``label`` and ``margin`` and ``floor`` (the bar's row for the 5 classes of the world).

The lines this child adds to the trace beyond the protocol's: ``select`` (the COCO ids of every image of the selection split, written when the data is built and
again for the stream a resume replaces it with), ``train_batch`` (the sha256 of the image batch, written by a ``tf.numpy_function`` added to ``train_ds``),
``restored`` (the digest of every weight and the optimizer step, written at the start of ``fit``, after every restore) and ``epoch_state`` (the same at each epoch
end). Prints ``@@DONE`` at the end.
"""

import dataclasses
import hashlib
import json
import sys

import _resume_protocol as protocol

protocol.child_environment()


def main(spec: dict) -> None:
    tf = protocol.start_tensorflow()

    import keras
    import numpy as np
    import pytest

    import train.api.recipes as recipes
    from tests.test_train.test_api import _detection_world as world
    from train.api.tasks import register_builtin_tasks
    from train.api.tasks.object_detection import ObjectDetectionConfig, ObjectDetectionTrainer

    patch = pytest.MonkeyPatch()
    world.patch_the_recipe(patch, margin=spec["margin"], floor=spec["floor"])
    recipes.register_builtin_models()
    register_builtin_tasks()

    def write(kind, **fields):
        with open(spec["trace"], "a") as handle:
            handle.write(json.dumps({"label": spec["label"], "kind": kind, **fields}) + "\n")
            handle.flush()

    def digest_of(arrays):
        return hashlib.sha256(b"".join(np.ascontiguousarray(a).tobytes() for a in arrays)).hexdigest()

    class Extra(keras.callbacks.Callback):
        def state(self):
            return {"weights": digest_of([w.numpy() for w in self.model.weights]), "iterations": protocol.steps_of(self.model)}

        def on_train_begin(self, logs=None):
            write("restored", **self.state())

        def on_epoch_end(self, epoch, logs=None):
            write("epoch_state", epoch=epoch, val_map50=float(logs["val_map50"]), **self.state())

    original_callbacks = ObjectDetectionTrainer._callbacks

    def callbacks(self, *arguments, **keywords):
        epoch_line, built = original_callbacks(self, *arguments, **keywords)
        built.append(Extra())
        return epoch_line, built

    ObjectDetectionTrainer._callbacks = callbacks

    def watcher(write_line):
        def record(images):
            write_line("train_batch", digest=hashlib.sha256(images.tobytes()).hexdigest())
            return images

        def watched(data, config):
            write_line("select", rows=sorted(data.select_ids.tolist()))

            def see(images, labels):
                seen = tf.numpy_function(record, [images], images.dtype)
                seen.set_shape(images.shape)
                return seen, labels

            return dataclasses.replace(data, train_ds=data.train_ds.map(see))

        return watched

    protocol.run_child(spec, ObjectDetectionTrainer, ObjectDetectionConfig, watcher)


if __name__ == "__main__":
    main(json.loads(sys.argv[1]))
