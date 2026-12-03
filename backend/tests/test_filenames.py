from app.utils.filenames import dataset_artifact_filename, sanitize_dataset_name


def test_dataset_artifact_filenames_follow_the_public_convention():
    assert dataset_artifact_filename("Penguins", "report") == "Penguins_report.pdf"
    assert dataset_artifact_filename("Penguins", "notebook") == "Penguins_notebook.ipynb"
    assert dataset_artifact_filename("Breast Cancer", "report") == "Breast_Cancer_report.pdf"


def test_dataset_names_are_sanitized_without_paths_or_invalid_characters():
    safe_name = sanitize_dataset_name(r"  ..\Breast Cancer /:<>?*  ")
    assert safe_name == "Breast_Cancer"
    assert all(character not in safe_name for character in '<>:"/\\|?*')
    assert ".." not in safe_name
    assert sanitize_dataset_name("  ") == "Dataset"
    assert sanitize_dataset_name("CON") == "_CON"


def test_report_format_filename_preserves_dataset_name():
    assert dataset_artifact_filename("Survey: 2025", "report", "html") == "Survey_2025_report.html"
