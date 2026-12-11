import numpy as np

with np.load(
    "empirical_lut.npz",
    allow_pickle=False
) as lut:

    distance_edges = lut["distance_edges"]

    range_error_edges = lut["range_error_edges"]
    bearing_error_edges = lut["bearing_error_edges"]

    range_pdf = lut["range_pdf"]
    bearing_pdf = lut["bearing_pdf"]

    sample_counts = lut["sample_counts"]

    print("Range PDF:", range_pdf.shape)
    print("Bearing PDF:", bearing_pdf.shape)
    print("Samples:", sample_counts)