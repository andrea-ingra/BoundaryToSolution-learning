"""utility

This module defines common variables and functions.

"""
import os
import errno


class Workspace(object):
    """The summary line for a class docstring should fit on one line.
    """
    def __init__(self, base_directory):
        self.base_directory = base_directory

    def output_name(self, filename='', sub_dir=''):
        """Generates output filename/directory.

        Returns:
            base_directory/sub_dir/filename
        """
        _dirname = self.base_directory if sub_dir=='' else self.base_directory + '/' + sub_dir
        if not os.path.exists(_dirname):
            try:
                os.makedirs(_dirname, 0o755)
            except OSError as exc:
                if exc.errno != errno.EEXIST:
                    raise
        return _dirname if filename=='' else _dirname + '/' + filename

    def clear_directory(self, sub_dir=''):
        """Removes all files from base_directory/sub_directory.
        """
        _dirpath = self.base_directory if sub_dir=='' else self.base_directory + '/' + sub_dir
        import shutil
        for filename in os.listdir(_dirpath):
            filepath = os.path.join(_dirpath, filename)
            try:
                shutil.rmtree(filepath)
            except OSError:
                os.remove(filepath)


    
