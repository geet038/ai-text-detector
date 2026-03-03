from setuptools import setup, find_packages

setup(
    name='ai-text-detection',
    version='0.1.0',
    description='AI vs Human Text Detection using ML',
    author='Geet038',
    packages=find_packages(),
    install_requires=[
        'pandas>=1.5.0',
        'numpy>=1.23.0',
        'scikit-learn>=1.2.0',
        'matplotlib>=3.6.0',
        'seaborn>=0.12.0',
        'joblib>=1.2.0',
    ],
    python_requires='>=3.8',
)
