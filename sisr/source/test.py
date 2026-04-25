from source.out import show_random_blocks


def show_random_predictions(model, test_dataset, count=3):
    return show_random_blocks(model=model, dataset=test_dataset, count=count)
