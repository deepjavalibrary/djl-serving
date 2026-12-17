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
package ai.djl.serving.util;

import org.testng.Assert;
import org.testng.annotations.Test;

public class ConfigManagerHostCheckTest {

    @Test
    public void testUnsetNoEnvDefaultsEnabled() {
        // Nothing configured and no SageMaker signal: the host check is on by default.
        Assert.assertTrue(ConfigManager.resolveManagementHostCheck(null, null));
    }

    @Test
    public void testUnsetSageMakerMultiModelDefaultsDisabled() {
        // A SageMaker multi-model endpoint container disables the check by default.
        Assert.assertFalse(ConfigManager.resolveManagementHostCheck(null, "true"));
        // The environment comparison is case-insensitive.
        Assert.assertFalse(ConfigManager.resolveManagementHostCheck(null, "TRUE"));
        Assert.assertFalse(ConfigManager.resolveManagementHostCheck(null, "True"));
    }

    @Test
    public void testUnsetSageMakerOtherValueDefaultsEnabled() {
        // Any value other than "true" leaves the default on.
        Assert.assertTrue(ConfigManager.resolveManagementHostCheck(null, "false"));
        Assert.assertTrue(ConfigManager.resolveManagementHostCheck(null, ""));
        Assert.assertTrue(ConfigManager.resolveManagementHostCheck(null, "1"));
    }

    @Test
    public void testExplicitValueAlwaysWins() {
        // An explicit value overrides the environment-derived default either way.
        Assert.assertTrue(ConfigManager.resolveManagementHostCheck("true", "true"));
        Assert.assertFalse(ConfigManager.resolveManagementHostCheck("false", null));
        Assert.assertFalse(ConfigManager.resolveManagementHostCheck("false", "true"));
        Assert.assertTrue(ConfigManager.resolveManagementHostCheck("true", null));
    }
}
