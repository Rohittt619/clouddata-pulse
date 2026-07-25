from setuptools import setup, find_packages

setup(
    name="clouddata-pulse",
    version="1.1.0",
    description="AI-native data lakehouse with XGBoost churn ML and a Gemini agentic retention copilot",
    author="CloudData-Pulse Contributors",
    packages=find_packages(where="src"),
    package_dir={"": "src"},
    python_requires=">=3.11",
    install_requires=[
        "pandas>=2.2.2",
        "numpy>=1.26.4",
        "pyarrow>=16.1.0",
        "scikit-learn>=1.5.0",
        "xgboost>=2.0.3",
        "imbalanced-learn>=0.12.3",
        "joblib>=1.4.2",
        "shap>=0.45.1",
        "google-generativeai>=0.7.2",
        "python-dotenv>=1.0.1",
        "streamlit>=1.36.0",
        "plotly>=5.22.0",
        "tenacity>=8.5.0",
    ],
    entry_points={
        "console_scripts": [
            "cdp-generate-data=generate_sample_data:main",
            "cdp-etl=etl_pipeline:main",
            "cdp-train=train_ml_model:main",
        ],
    },
)
