# utils/model_builder.py
import tensorflow as tf
from tensorflow.keras import layers as L, models as M

def build_mtl_model(input_shape=(128, 128, 3), n_methods=5, train_backbone=False):
    """
    Multi-task model (binary real/fake + 5-way manipulation type)
    using MobileNetV2 backbone.
    """
    inp = L.Input(shape=input_shape, name="input")

    # light, fast aug that helps generalization
    x = L.RandomFlip("horizontal", name="aug_flip")(inp)
    x = L.RandomContrast(0.1, name="aug_contrast")(x)
    x = L.RandomBrightness(0.1, name="aug_brightness")(x)

    base = tf.keras.applications.MobileNetV2(
        input_shape=input_shape,
        include_top=False,
        weights="imagenet"
    )
    base.trainable = train_backbone  # start frozen, unfreeze later for fine-tune
    x = base(x, training=False)

    x = L.GlobalAveragePooling2D(name="gap")(x)
    x = L.Dropout(0.3, name="head_dropout")(x)

    out_bin    = L.Dense(1, activation="sigmoid", name="bin")(x)
    out_method = L.Dense(n_methods, activation="softmax", name="method")(x)

    model = M.Model(inp, [out_bin, out_method], name="mtl_mobilenetv2")
    return model
