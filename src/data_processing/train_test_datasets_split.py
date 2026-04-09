import pandas as pd
import random

def count_rows_num(src_csv="src.csv", col="Mutation Status"):
    csv = pd.read_csv(src_csv)
    counts = dict()

    for x in [0,1,2]:
        counts[x] = 0
        for id,row in csv.iterrows():
            if row[col] == x:
                counts[x]+=1
    return counts

def select_data_by_rules(statistic, train_ratio=0.7, cross_validation=True, val_fold_num=5, src_csv="src.csv",
                         train_file="train.csv", test_file="test.csv", r_seed=42, col="OS"):
    """
    Select data based on rules and split into training and testing sets.

    :param statistic: Dictionary containing statistical data for defining data selection rules
    :param train_ratio: Training data ratio, default is 0.7
    :param cross_validation: Whether to perform cross-validation, default is True
    :param val_fold_num: Number of folds for cross-validation, default is 5
    :param src_csv: Source CSV file path
    :param train_file: Training set output file path
    :param test_file: Testing set output file path
    :param r_seed: Random seed for reproducibility
    :param col: Column name used for data selection, default is "OS"
    """
    # Set random seed to ensure reproducibility
    random.seed(r_seed)
    # Read source CSV file
    src = pd.read_csv(src_csv)

    # Initialize training and testing data lists
    train_data_list = []
    test_data_list = []
    count = 0
    # Iterate through statistics and select data based on rules
    for type, num in statistic.items():
        # Calculate the number of test samples
        test_num = int(num * (1 - train_ratio) + 0.5)
        train_num = num - test_num
        # Select data based on conditions
        df = src[(src[col] == type)]
        if df.empty:
            continue
        # Select required columns
        selected_data = df[["Slice ID", "Mutation Status"]]
        # Randomly select test data
        test_data = selected_data.sample(n=test_num, random_state=r_seed)
        # Remove test data from selected data to get training data
        train_data = selected_data.drop(test_data.index)
        # If cross-validation is needed, add fold column to training data
        if cross_validation:
            fold_list = list()
            for _ in range(len(train_data)):
                fold_list.append(count % val_fold_num)
                count += 1
            train_data['fold'] = fold_list

        # Add processed data to corresponding lists
        test_data_list.append(test_data)
        train_data_list.append(train_data)
        # Print data information
        print(f"{type}_train_{train_num}_test_{test_num}")

    # Write training and testing data to files
    pd.concat(test_data_list).to_csv(test_file, index=False)
    pd.concat(train_data_list).to_csv(train_file, index=False)


if __name__ == '__main__':
    # Split validation and training sets based on OS
    column = "Mutation Status"
    path = r"../datasets/ras_data.csv"
    # Get statistical data for defining data selection rules
    statistic = count_rows_num(src_csv=path, col = column)
    # Print statistical data
    print(statistic)
    # Call function to execute data selection and splitting
    select_data_by_rules(statistic, src_csv=path, col=column)