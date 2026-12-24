"""Model definitions and losses (Keras 3, backend independent)."""
import keras
from keras import layers as L
from keras import ops


BACKBONES = {
    "EfficientNetV2B0": (keras.applications.EfficientNetV2B0, "imagenet255",
                         ["block1a_project_activation", "block2b_add", "block4a_expand_activation", "block6a_expand_activation"]),
    "DenseNet121": (keras.applications.DenseNet121, "torch",
                    ["conv1_relu", "pool2_conv", "pool3_conv", "pool4_conv"]),
    "ResNet50V2": (keras.applications.ResNet50V2, "tf",
                   ["conv1_conv", "conv2_block3_1_relu", "conv3_block4_1_relu", "conv4_block6_1_relu"]),
}


def _imagenet_input(x, mode):
    """[0,1] gray -> 3-channel tensor scaled the way each backbone was pretrained."""
    x = L.Concatenate(name="to_rgb")([x, x, x])
    if mode == "imagenet255":                    # EfficientNetV2 rescales internally from 0-255
        return L.Rescaling(255.0, name="scale")(x)
    if mode == "tf":
        return L.Rescaling(2.0, offset=-1.0, name="scale")(x)
    return L.Normalization(mean=[0.485, 0.456, 0.406], variance=[0.229 ** 2, 0.224 ** 2, 0.225 ** 2],
                           name="scale")(x)


def backbone(name, inp, weights="imagenet"):
    fn, mode, skips = BACKBONES[name]
    return fn(include_top=False, weights=weights, input_tensor=_imagenet_input(inp, mode)), skips


def baseline_cnn(size=512):
    inp = keras.Input((size, size, 1), name="image")
    x = inp
    for f in (16, 32, 64, 128, 128):
        x = L.Conv2D(f, 3, padding="same", use_bias=False)(x)
        x = L.BatchNormalization(momentum=0.9)(x)
        x = L.ReLU()(x)
        x = L.MaxPooling2D()(x)
    x = L.GlobalAveragePooling2D()(x)
    x = L.Dropout(0.4)(x)
    return keras.Model(inp, L.Dense(1, activation="sigmoid", dtype="float32", name="label")(x), name="baseline_cnn")


def plain_classifier(name, size=512, weights="imagenet"):
    """Conventional transfer learning: backbone + global average pooling."""
    inp = keras.Input((size, size, 1), name="image")
    bb, _ = backbone(name, inp, weights)
    x = L.GlobalAveragePooling2D()(bb.output)
    x = L.Dropout(0.4)(x)
    return keras.Model(inp, L.Dense(1, activation="sigmoid", dtype="float32", name="label")(x), name=f"{name}_gap")


def conv_bn(x, f, name=None):
    x = L.Conv2D(f, 3, padding="same", use_bias=False)(x)
    x = L.BatchNormalization(momentum=0.9)(x)
    return L.ReLU(name=name)(x)


def guided_classifier(name, size=512, weights="imagenet"):
    """Transfer learning + a stone heat map (stride 8) that is supervised with the masks.
    The image score is the strongest heat-map response, so the decision must come from a location."""
    inp = keras.Input((size, size, 1), name="image")
    bb, skips = backbone(name, inp, weights)
    s8, s16 = bb.get_layer(skips[2]).output, bb.get_layer(skips[3]).output
    ctx = L.UpSampling2D(2, interpolation="bilinear")(conv_bn(s16, 128))
    x = conv_bn(L.Concatenate()([conv_bn(s8, 128), ctx]), 128)
    x = L.SpatialDropout2D(0.2)(x)
    x = conv_bn(x, 64)
    heat = L.Conv2D(1, 1, activation="sigmoid", dtype="float32", name="heat",
                    bias_initializer=keras.initializers.Constant(-4.0))(x)
    score = L.GlobalMaxPooling2D(name="label", dtype="float32")(heat)
    return keras.Model(inp, {"label": score, "heat": heat}, name=f"{name}_guided")


def conv_ln(x, f):
    """Conv + per-pixel layer norm: identical behaviour on training patches and on whole images,
    where batch norm drifts because patches contain far more stone than a full slice."""
    x = L.Conv2D(f, 3, padding="same", use_bias=False)(x)
    return L.Activation("gelu")(L.LayerNormalization(epsilon=1e-3)(x))


def unet(name="EfficientNetV2B0", size=None, weights="imagenet", filters=(192, 96, 64, 32, 24)):
    """U-Net with an ImageNet encoder. Fully convolutional: any side divisible by 32 works."""
    inp = keras.Input((size, size, 1), name="image")
    if name == "scratch":
        x, feats = inp, []
        for f in (24, 48, 96, 160):
            x = conv_ln(conv_ln(x, f), f)
            feats.append(x)
            x = L.MaxPooling2D()(x)
        x = conv_ln(conv_ln(x, 256), 256)
        for f, s in zip((160, 96, 48, 24), feats[::-1]):
            x = L.Concatenate()([L.UpSampling2D(2, interpolation="bilinear")(x), s])
            x = conv_ln(conv_ln(x, f), f)
    else:
        bb, skips = backbone(name, inp, weights)
        feats = [bb.get_layer(s).output for s in skips]     # strides 2, 4, 8, 16
        x = conv_ln(feats[-1], filters[0])                  # stones are small: stride 16 is deep enough
        for f, s in zip(filters[1:4], feats[-2::-1]):
            x = L.Concatenate()([L.UpSampling2D(2, interpolation="bilinear")(x), s])
            x = conv_ln(conv_ln(x, f), f)
        full = conv_ln(conv_ln(inp, 16), 16)                # full-resolution edges for exact borders
        x = L.Concatenate()([L.UpSampling2D(2, interpolation="bilinear")(x), full])
        x = conv_ln(conv_ln(x, filters[4]), filters[4])
    out = L.Conv2D(1, 1, activation="sigmoid", dtype="float32", name="mask",
                   bias_initializer=keras.initializers.Constant(-5.0))(x)   # start from 'almost all background'
    return keras.Model(inp, out, name=f"unet_{name}")


# ---------------------------------------------------------------- losses
def focal_heat(y, p):
    """Penalty for heat-map cells; positives are rare, so they get their own mean."""
    y, p = ops.cast(y, "float32"), ops.clip(ops.cast(p, "float32"), 1e-5, 1 - 1e-5)
    pos = -y * ops.square(1 - p) * ops.log(p)
    neg = -(1 - y) * ops.square(p) * ops.log(1 - p)
    return (ops.sum(pos) + ops.sum(neg)) / (ops.sum(y) + 10.0)


def dice_bce(y, p):
    """Per-image soft Dice (equal say for small stones) + BCE. Empty masks add BCE only."""
    y, p = ops.cast(y, "float32"), ops.clip(ops.cast(p, "float32"), 1e-6, 1 - 1e-6)
    ax = (1, 2, 3)
    inter, sy, sp = ops.sum(y * p, ax), ops.sum(y, ax), ops.sum(p, ax)
    has = ops.cast(sy > 0, "float32")
    dice = 1 - (2 * inter + 1) / (sy + sp + 1)
    bce = -ops.sum(y * ops.log(p) + (1 - y) * ops.log(1 - p), ax) / (sy + 1000.0)
    return ops.sum(dice * has) / (ops.sum(has) + 1e-6) + ops.mean(bce)


def soft_dice(y, p):
    """Training-time Dice at threshold 0.5, over images that contain a stone."""
    y, b = ops.cast(y, "float32"), ops.cast(p > 0.5, "float32")
    ax = (1, 2, 3)
    has = ops.cast(ops.sum(y, ax) > 0, "float32")
    d = 2 * ops.sum(y * b, ax) / (ops.sum(y, ax) + ops.sum(b, ax) + 1e-6)
    return ops.sum(d * has) / (ops.sum(has) + 1e-6)
