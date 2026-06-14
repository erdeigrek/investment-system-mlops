def main() -> None:
    import ids.backtesting.engine
    import ids.config.settings
    import ids.data.dataset
    import ids.data.market_data
    import ids.features.price_features
    import ids.features.sentiment_features
    import ids.models.strategy
    import ids.models.targets

    print("OK: core ids modules import successfully")


if __name__ == "__main__":
    main()
