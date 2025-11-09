import pytest
from unittest.mock import patch, MagicMock
from core_trading_engine.execution import OrderExecutor

@patch('core_trading_engine.execution.requests.Session.post')
def test_submit_order_success(mock_post):
    mock_resp = MagicMock()
    mock_resp.status_code = 200
    mock_resp.json.return_value = {'id': '123', 'status': 'filled'}
    mock_post.return_value = mock_resp

    executor = OrderExecutor(api_key='fakekey', api_url='http://fakeapi')
    result = executor.submit_order('AAPL', 'buy', 10)
    assert result['id'] == '123'

@patch('core_trading_engine.execution.requests.Session.post')
def test_submit_order_failure(mock_post):
    mock_post.side_effect = Exception("Network error")
    executor = OrderExecutor(api_key='fakekey', api_url='http://fakeapi')
    result = executor.submit_order('AAPL', 'buy', 10)
    assert result is None

@patch('core_trading_engine.execution.requests.Session.get')
def test_check_order_status_success(mock_get):
    mock_resp = MagicMock()
    mock_resp.status_code = 200
    mock_resp.json.return_value = {'status': 'filled'}
    mock_get.return_value = mock_resp

    executor = OrderExecutor(api_key='fakekey', api_url='http://fakeapi')
    status = executor.check_order_status('123')
    assert status == 'filled'
