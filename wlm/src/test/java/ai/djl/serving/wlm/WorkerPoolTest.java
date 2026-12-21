/*
 * Copyright 2026 Amazon.com, Inc. or its affiliates. All Rights Reserved.
 *
 * Licensed under the Apache License, Version 2.0 (the "License"). You may not use this file except in compliance
 * with the License. A copy of the License is located at
 *
 * http://aws.amazon.com/apache2.0/
 *
 * or in the "license" file accompanying this file. This file is distributed on an "AS IS" BASIS, WITHOUT WARRANTIES
 * OR CONDITIONS OF ANY KIND, either express or implied. See the License for the specific language governing permissions
 * and limitations under the License.
 */
package ai.djl.serving.wlm;

import ai.djl.Device;
import ai.djl.modality.Input;
import ai.djl.modality.Output;

import org.testng.Assert;
import org.testng.annotations.Test;

import java.util.List;

public class WorkerPoolTest {

    @Test
    public void testFullyScaledCountsRunningWorkersOnly() {
        WorkLoadManager wlm = new WorkLoadManager();
        try {
            WorkerPool<Input, Output> pool = wlm.registerWorkerPool(new StubConfig());
            pool.initWorkers(null, 2, 2);
            Assert.assertTrue(pool.isFullyScaled());

            pool.getWorkers().get(0).shutdown(WorkerState.WORKER_STOPPED);
            // the stopped worker stays in the pool until it is cleaned up
            Assert.assertEquals(pool.getWorkers().size(), 2);
            Assert.assertFalse(pool.isFullyScaled());
        } finally {
            wlm.close();
        }
    }

    private static final class StubConfig extends WorkerPoolConfig<Input, Output> {

        StubConfig() {
            id = "stub";
            uid = "stub";
            queueSize = 10;
            batchSize = 1;
            maxBatchDelayMillis = 100;
            maxIdleSeconds = 60;
            setMinMaxWorkers(2, 2);
        }

        /** {@inheritDoc} */
        @Override
        public Device withDefaultDevice(String deviceName) {
            return Device.cpu(); // without loading an engine
        }

        /** {@inheritDoc} */
        @Override
        public void load(Device device) {
            // nothing to load
        }

        /** {@inheritDoc} */
        @Override
        public ThreadConfig<Input, Output> newThread(Device device) {
            return new ThreadConfig<>(device) {

                /** {@inheritDoc} */
                @Override
                public void run(List<Job<Input, Output>> inputs) {
                    // no job is sent
                }

                /** {@inheritDoc} */
                @Override
                public void close() {
                    // nothing to close
                }
            };
        }

        /** {@inheritDoc} */
        @Override
        public void initialize() {
            // nothing to initialize
        }

        /** {@inheritDoc} */
        @Override
        public void close() {
            // nothing to close
        }

        /** {@inheritDoc} */
        @Override
        public Status getStatus() {
            return Status.READY;
        }

        /** {@inheritDoc} */
        @Override
        public boolean isParallelLoading() {
            return false;
        }

        /** {@inheritDoc} */
        @Override
        public String[] getLoadOnDevices() {
            return new String[] {"cpu"};
        }
    }
}
