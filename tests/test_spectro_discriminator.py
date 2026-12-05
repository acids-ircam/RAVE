import gin
import pytest
import torch
import torch.nn as nn

from rave import spectro_discriminator

gin.enter_interactive_mode()

def _parse_v4_config(bindings=None):
    gin.clear_config()
    gin.parse_config_files_and_bindings(["v4.gin"], bindings or [])


def test_v4_spectro_discriminator_forward():
    _parse_v4_config([
        "spectro_discriminator.SpectroDiscriminator.capacity = 2",
    ])

    discriminator = gin.get_configurable(
        "spectro_discriminator.SpectroDiscriminator")()
    x = torch.randn(2, 1, 4096*16)

    with torch.no_grad():
        features = discriminator(x)

    assert len(features) == 6
    for scale_features in features:
        assert len(scale_features) == 7
        for feature_map in scale_features:
            assert feature_map.shape[0] == x.shape[0]
            assert feature_map.ndim == 4
            assert torch.isfinite(feature_map).all()


def _small_discriminator(norm, n_channels=1):
    return spectro_discriminator.SpectroDiscriminator(
        n_ffts=[256, 512], hop_lengths=[64, 128], capacity=4, channels=[1, 2, 4, 4, 4, 8],
        n_channels=n_channels, norm=norm)


@pytest.mark.parametrize("n_channels", [1, 2])
def test_discriminator_norm_layers(n_channels):
    instance = _small_discriminator("instance", n_channels)
    group = _small_discriminator("group", n_channels)
    assert not any(isinstance(m, nn.GroupNorm) for m in instance.modules())
    assert not any(isinstance(m, nn.InstanceNorm2d) for m in group.modules())
    # same modules in the same order: the group norm only adds its per-channel affine tensors
    kept = [k for k in group.state_dict() if k.split(".")[-2] not in ("ln1", "ln2", "pre_ln")]
    assert list(instance.state_dict()) == kept
    x = torch.randn(2, n_channels, 4096)
    for discriminator in (instance, group):
        features = discriminator.discriminators(x)
        assert all(torch.isfinite(f).all() for scale in features for f in scale)


def test_discriminator_norm_from_gin():
    gin.clear_config()
    gin.parse_config("spectro_discriminator.SpectroDiscriminator.norm = 'group'")
    discriminator = spectro_discriminator.SpectroDiscriminator(
        n_ffts=[256], hop_lengths=[64], capacity=4, channels=[1, 2, 4, 4, 4, 8])
    gin.clear_config()
    assert any(isinstance(m, nn.GroupNorm) for m in discriminator.modules())


def test_discriminator_unknown_norm():
    with pytest.raises(ValueError):
        _small_discriminator("batch")


def test_v4_config_uses_group_norm():
    _parse_v4_config(["spectro_discriminator.SpectroDiscriminator.capacity = 2"])
    discriminator = gin.get_configurable("spectro_discriminator.SpectroDiscriminator")()
    assert any(isinstance(m, nn.GroupNorm) for m in discriminator.modules())
    assert not any(isinstance(m, nn.InstanceNorm2d) for m in discriminator.modules())


def test_v4_config_norm_can_be_overridden():
    _parse_v4_config(["spectro_discriminator.SpectroDiscriminator.capacity = 2",
                      "spectro_discriminator.SpectroDiscriminator.norm = 'instance'"])
    discriminator = gin.get_configurable("spectro_discriminator.SpectroDiscriminator")()
    assert any(isinstance(m, nn.InstanceNorm2d) for m in discriminator.modules())


def test_discriminator_norm_is_required():
    # no norm in the config: building the discriminator fails (no silent default)
    gin.clear_config()
    with pytest.raises(RuntimeError, match="norm"):
        spectro_discriminator.SpectroDiscriminator(
            n_ffts=[256], hop_lengths=[64], capacity=4, channels=[1, 2, 4, 4, 4, 8])
