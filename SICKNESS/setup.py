

from setuptools import setup, find_packages

setup(
    name='sicknesskd',
    version='0.1.0',
    python_requires='>=3.8',


    packages=find_packages(exclude=['tests*']),


    install_requires=[
        'torch>=1.10.0',
        'h5py>=3.0.0',
        'numpy>=1.20.0',
    ],


    extras_require={
        'viz': ['matplotlib>=3.3.0'],
        'dev': ['pytest>=6.0.0'],
        'all': ['matplotlib>=3.3.0', 'pytest>=6.0.0'],
    },


    include_package_data=True,


    classifiers=[
        'Development Status :: 3 - Alpha',
        'Intended Audience :: Science/Research',
        'Topic :: Scientific/Engineering :: Artificial Intelligence',
        'Programming Language :: Python :: 3',
        'Programming Language :: Python :: 3.8',
        'Programming Language :: Python :: 3.9',
        'Programming Language :: Python :: 3.10',
        'Programming Language :: Python :: 3.11',
    ],
)
