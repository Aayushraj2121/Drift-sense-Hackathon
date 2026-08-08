# DRAM Dataset Download

The complete synthetic DRAM registration dataset contains 13,000 reference images, 13,000 search images, 13,000 debug previews, and `labels.csv`.

The complete project archive is being uploaded to this Google Drive folder:

https://drive.google.com/drive/folders/1tWIhn_lDPQA0GlnCP3W6ivRbWqcJFaj3

The archive is named `DRAM_Datasets_full_project.zip` and is approximately 22.03 GB. It contains the full `DRAM Datasets` project, including the dataset, labels, generator source, and local Python environments. Download it after the upload finishes and the file appears in the folder.

After downloading, extract the archive. The generated files are available under `dataset/reference`, `dataset/search`, `dataset/debug_preview`, and `dataset/labels`.

The Python generator is append-only. It preserves existing generated samples and produces clean grayscale references with progressively harder search-only capture degradation.
