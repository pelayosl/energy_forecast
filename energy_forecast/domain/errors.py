"""Domain exceptions of the forecasting system."""


class DataLoadError(Exception):
    '''The source data could not be loaded'''


class ValidationError(Exception):
    '''The data does not meet the input contract'''


class SchemaError(ValidationError):
    '''Required columns are missing from the source data'''


class OriginOutOfRangeError(ValidationError):
    '''The forecast origin is outside the period an external source can serve (e.g. Open-Meteo's ~3 months back)'''


class InsufficientHistoryError(Exception):
    '''There is not enough history before the origin to compute lags and rolling means'''


class ModelNotFoundError(Exception):
    '''There is no trained model to load'''


class ExternalServiceError(Exception):
    '''An external service failed (Open-Meteo, NVIDIA API Catalog)'''


class ExternalTimeoutError(ExternalServiceError):
    '''An external service did not answer in time'''


class ForecastNotFoundError(Exception):
    '''There is no stored forecast for the requested origin (or none at all)'''


class SummaryNotStoredError(Exception):
    '''The stored forecast has no saved summary to explain it from (saved before summaries were stored)'''


class PipelineAlreadyRunningError(Exception):
    '''A pipeline run is already in progress in this process; only one runs at a time'''
