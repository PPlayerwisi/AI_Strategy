"""Entry point for the persistent neuroplayer PPO training system.

The former generation-based trainer is retained in legacy_train_manager.py for
reference only. New experiments should use this custom PyTorch PPO pipeline.
"""
from neuroplayer_trainer import main


if __name__ == "__main__":
    main()
