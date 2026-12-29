import sys
import types
import unittest
from unittest import mock

from djl_python.aws.cloud_watch import CloudWatch


class TestCloudWatch(unittest.TestCase):

    def test_client_init_failure_does_not_raise(self):
        """A container without an AWS region must still load the model."""
        boto3 = types.ModuleType("boto3")
        boto3.client = mock.Mock(side_effect=Exception("no region"))
        with mock.patch.dict(sys.modules, {"boto3": boto3}):
            cloud_watch = CloudWatch()
        self.assertFalse(cloud_watch.client)
        cloud_watch.post("create_session")


if __name__ == "__main__":
    unittest.main()
