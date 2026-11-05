from arff_reader import load_arff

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
