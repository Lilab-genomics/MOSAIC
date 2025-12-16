import numpy as np


def parse_fasta(dir, number=None):
    """Parse FASTA file (with labels)"""
    print("Start parsing FASTA file (with labels):", dir)
    names, sequences, labels = [], [], []
    if number is None:
        number = -1
    with open(dir, 'r') as f:
        data = f.readlines()
        for i in range(0, len(data[:number]), 2):
            line = data[i]
            if line.startswith('>'):
                # Extract label (the part after '|')
                label = int(line.split('|')[-1])
                labels.append(label)
                # Extract name and remove the '|label' part
                name = line.strip()[1:].split('|')[0]
                names.append(name)
                sequences.append(data[i + 1].strip())
    print(f"Parsing completed, read {len(names)} sequences")
    return np.array(names), np.array(sequences), np.array(labels)
