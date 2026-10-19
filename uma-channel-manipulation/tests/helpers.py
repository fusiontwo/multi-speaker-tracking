"""Shared configuration fixtures."""


def source_for(enabled):
    return 'CHANNEL_ENABLED = ' + repr({ch: ch in enabled for ch in range(1, 17)}) + '\n'
