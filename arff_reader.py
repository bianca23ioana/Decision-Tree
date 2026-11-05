def load_arff(file_path):
    attributes = []
    data = []
    reading_data = False

    with open(file_path, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()

            if not line or line.startswith('%'):
                continue

            #ATTRIBUTES
            if line.lower().startswith('@attribute'):
                parts = line.split()
                attributes.append(parts[1])

            #DATA
            elif line.lower().startswith('@data'):
                reading_data = True
                continue

            elif reading_data:
                row = [val.strip() for val in line.split(',')]
                if len(row) == len(attributes):
                    data.append(row)

    return attributes, data
