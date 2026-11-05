from arff_reader import load_arff
from arff_reader import load_arff_with_types
from preprocessing import discretize_numeric_attributes

weather_attributes, weather_data = load_arff("datasets/weather.nominal.arff")

soybean_attributes, soybean_data = load_arff("datasets/soybean_modify.arff")

def display_dataset_info(name, attributes, data):

    print("\n" + "=" * 50)
    print("DATASET:", name)
    print("=" * 50)

    print("\nNumber of attributes:", len(attributes))
    print("Number of records:", len(data))

    print("\nAttributes:")
    for attribute in attributes:
        print("-", attribute)

    print("\nFirst 5 records:")
    for row in data[:5]:
        print(row)

    print("\nLast attribute (target class):", attributes[-1])

    weather_attributes, weather_types, weather_data = load_arff_with_types(
        "datasets/weather.nominal.arff"
    )

    soybean_attributes, soybean_types, soybean_data = load_arff_with_types(
        "datasets/soybean_modify.arff"
    )

    weather_processed_data, weather_numeric_attributes = (
        discretize_numeric_attributes(
            weather_attributes,
            weather_types,
            weather_data
        )
    )

    soybean_processed_data, soybean_numeric_attributes = (
        discretize_numeric_attributes(
            soybean_attributes,
            soybean_types,
            soybean_data
        )
    )

    print("\n========== DISCRETIZATION RESULTS ==========")

    print("\nWEATHER:")
    print("Numeric attributes:", weather_numeric_attributes)
    print("Original first row:", weather_data[0])
    print("Processed first row:", weather_processed_data[0])

    print("\nSOYBEAN:")
    print("Numeric attributes:", soybean_numeric_attributes)
    print("Original first row:", soybean_data[0])
    print("Processed first row:", soybean_processed_data[0])

display_dataset_info(
    "Weather",
    weather_attributes,
    weather_data
)

display_dataset_info(
    "Soybean",
    soybean_attributes,
    soybean_data
)
