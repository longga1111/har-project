# Source: generated with AI assistance (Anthropic Claude, Opus 5.5, Dec 2026) by
# refactoring the project notebook into a module.
# See 'Code sources and AI use' in README.md.
"""EfficientNetB0 transfer-learning model: input pipeline, model and two-stage training."""
import time

import numpy as np
import tensorflow as tf
from tensorflow import keras

from . import config

AUTOTUNE = tf.data.AUTOTUNE


def setup_tensorflow(seed=config.SEED):
    """Enable GPU memory growth, and mixed precision when a GPU is present."""
    gpus = tf.config.list_physical_devices("GPU")
    for gpu in gpus:
        tf.config.experimental.set_memory_growth(gpu, True)
    if gpus:
        keras.mixed_precision.set_global_policy("mixed_float16")
    keras.utils.set_random_seed(seed)
    return len(gpus)


# ── Input pipeline ───────────────────────────────────────────────────────
def load_image(path, image_size=config.IMAGE_SIZE):
    """Read a JPEG and letterbox it to ``image_size`` (pixel range 0-255).

    EfficientNet in Keras normalises inputs internally, so no rescaling is done here.
    """
    img = tf.io.read_file(path)
    img = tf.image.decode_jpeg(img, channels=3, dct_method="INTEGER_FAST")
    img = tf.image.resize_with_pad(img, image_size[0], image_size[1], method="bilinear")
    return tf.cast(img, tf.float32)


def _sample_beta(n, alpha):
    g1 = tf.random.gamma([n], alpha)
    g2 = tf.random.gamma([n], alpha)
    return g1 / (g1 + g2)


def _mixup(images, labels):
    b = tf.shape(images)[0]
    lam = _sample_beta(b, config.MIXUP_ALPHA)
    lx = tf.cast(tf.reshape(lam, [b, 1, 1, 1]), images.dtype)
    ly = tf.cast(tf.reshape(lam, [b, 1]), labels.dtype)
    idx = tf.random.shuffle(tf.range(b))
    return (images * lx + tf.gather(images, idx) * (1.0 - lx),
            labels * ly + tf.gather(labels, idx) * (1.0 - ly))


def _maybe_mixup(images, labels):
    return tf.cond(tf.random.uniform([]) < config.MIXUP_PROB,
                   lambda: _mixup(images, labels), lambda: (images, labels))


def make_dataset(frame, class_names, training):
    """tf.data pipeline: decode → batch → one-hot labels (→ MixUp when training)."""
    lookup = {name: i for i, name in enumerate(class_names)}
    label_ids = frame["label"].map(lookup).values.astype("int32")
    ds = tf.data.Dataset.from_tensor_slices((frame["filepath"].values, label_ids))
    if training:
        ds = ds.shuffle(min(len(frame), config.SHUFFLE_BUFFER),
                        seed=config.SEED, reshuffle_each_iteration=True)
    ds = ds.map(lambda p, y: (load_image(p), y), num_parallel_calls=AUTOTUNE)
    if not training:
        ds = ds.cache()
    ds = ds.batch(config.BATCH_SIZE, drop_remainder=training)
    n_classes = len(class_names)
    ds = ds.map(lambda x, y: (x, tf.one_hot(y, n_classes)), num_parallel_calls=AUTOTUNE)
    if training:
        ds = ds.map(_maybe_mixup, num_parallel_calls=AUTOTUNE)
    return ds.prefetch(AUTOTUNE)


# ── Model ────────────────────────────────────────────────────────────────
def build_model(num_classes):
    """EfficientNetB0 (ImageNet weights, frozen) + augmentation + small classifier head."""
    augmentation = keras.Sequential([
        keras.layers.RandomFlip("horizontal"),
        keras.layers.RandomRotation(0.10),
        keras.layers.RandomZoom(0.15),
        keras.layers.RandomTranslation(0.10, 0.10),
        keras.layers.RandomContrast(0.10),
    ], name="augmentation")

    inputs = keras.Input(shape=(*config.IMAGE_SIZE, 3))
    backbone = keras.applications.EfficientNetB0(
        include_top=False, weights="imagenet", input_shape=(*config.IMAGE_SIZE, 3))
    backbone.trainable = False
    x = augmentation(inputs)
    x = backbone(x, training=False)
    x = keras.layers.GlobalAveragePooling2D()(x)
    x = keras.layers.BatchNormalization()(x)
    x = keras.layers.Dropout(config.DROPOUT)(x)
    outputs = keras.layers.Dense(num_classes, activation="softmax", dtype="float32")(x)
    return keras.Model(inputs, outputs, name="EfficientNetB0_HAR"), backbone


def _compile(model, lr, weight_decay):
    model.compile(
        optimizer=keras.optimizers.AdamW(learning_rate=lr, weight_decay=weight_decay),
        loss=keras.losses.CategoricalCrossentropy(label_smoothing=config.LABEL_SMOOTHING),
        metrics=["accuracy"],
        steps_per_execution=config.STEPS_PER_EXEC,
    )


def _unfreeze_top(backbone, last_n):
    """Unfreeze the last ``last_n`` layers; BatchNorm layers stay frozen."""
    backbone.trainable = True
    for layer in backbone.layers[:-last_n]:
        layer.trainable = False
    for layer in backbone.layers:
        if isinstance(layer, keras.layers.BatchNormalization):
            layer.trainable = False


def train(model, backbone, train_ds, val_ds, ckpt_path,
          warmup_epochs=config.WARMUP_EPOCHS, finetune_epochs=config.FINETUNE_EPOCHS):
    """Stage 1: train the head. Stage 2: fine-tune the top of the backbone.

    The best weights by validation accuracy are kept (saved to ``ckpt_path``).
    Returns the merged Keras history and the two stage durations in seconds.
    """
    checkpoint = keras.callbacks.ModelCheckpoint(
        str(ckpt_path), monitor="val_accuracy", mode="max",
        save_best_only=True, save_weights_only=True, verbose=1)

    _compile(model, lr=config.LR_HEAD, weight_decay=1e-4)
    print(f"\n=== Stage 1: warm-up ({warmup_epochs} epochs, backbone frozen) ===")
    t0 = time.time()
    h1 = model.fit(train_ds, validation_data=val_ds, epochs=warmup_epochs,
                   callbacks=[checkpoint], verbose=1)
    warmup_time = time.time() - t0

    _unfreeze_top(backbone, config.FINE_TUNE_LAST_N)
    steps = int(tf.data.experimental.cardinality(train_ds).numpy())
    schedule = keras.optimizers.schedules.CosineDecay(
        initial_learning_rate=config.LR_FINE,
        decay_steps=max(1, steps * finetune_epochs), alpha=0.1)
    _compile(model, lr=schedule, weight_decay=5e-5)
    print(f"\n=== Stage 2: fine-tune ({finetune_epochs} epochs, "
          f"last {config.FINE_TUNE_LAST_N} backbone layers) ===")
    t0 = time.time()
    h2 = model.fit(train_ds, validation_data=val_ds,
                   initial_epoch=warmup_epochs, epochs=warmup_epochs + finetune_epochs,
                   callbacks=[checkpoint,
                              keras.callbacks.EarlyStopping(
                                  monitor="val_loss", patience=config.EARLY_STOP_PATIENCE,
                                  restore_best_weights=True, verbose=1),
                              keras.callbacks.TerminateOnNaN()],
                   verbose=1)
    finetune_time = time.time() - t0

    model.load_weights(str(ckpt_path))
    history = {}
    for h in (h1, h2):
        for k, v in h.history.items():
            history.setdefault(k, []).extend(float(x) for x in v)
    return history, warmup_time, finetune_time


def predict_paths(model, paths, batch_size=8):
    """Class probabilities for a list of image paths."""
    ds = (tf.data.Dataset.from_tensor_slices(np.asarray(paths, dtype=str))
          .map(load_image, num_parallel_calls=AUTOTUNE)
          .batch(batch_size).prefetch(AUTOTUNE))
    return model.predict(ds, verbose=0)
