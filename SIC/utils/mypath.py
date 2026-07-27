"""
Forked from SCAN (https://github.com/wvangansbeke/Unsupervised-Classification).
"""
import os

from utils.paths import DATA_DIR


class MyPath(object):
    @staticmethod
    def db_root_dir(database=''):
        db_names = {'cifar-10', 'stl-10', 'cifar-20', 'imagenet', 'imagenet_10', 'imagenet_dog',
                    'imagenet_tiny', 'imagenet_50', 'imagenet_100', 'imagenet_200'}
        assert(database in db_names)

        # Datasets live in the shared repo-root data/ dir (see utils.paths.DATA_DIR).
        if database == 'cifar-10':            # contains cifar-10-batches-py/
            return DATA_DIR

        elif database == 'cifar-20':          # contains cifar-100-python/
            return DATA_DIR

        elif database == 'stl-10':            # contains stl10_binary/
            return DATA_DIR

        elif database in ['imagenet_10', 'imagenet_dog', 'imagenet_tiny']:   # flat/nested folders under data/
            return DATA_DIR

        elif database in ['imagenet', 'imagenet_50', 'imagenet_100', 'imagenet_200']:
            return os.path.join(DATA_DIR, 'ImageNet')

        else:
            raise NotImplementedError
