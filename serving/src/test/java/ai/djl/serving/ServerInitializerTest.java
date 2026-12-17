/*
 * Copyright 2020 Amazon.com, Inc. or its affiliates. All Rights Reserved.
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
package ai.djl.serving;

import ai.djl.serving.plugins.FolderScanPluginManager;
import ai.djl.serving.util.ConfigManager;
import ai.djl.serving.util.Connector;

import io.netty.channel.local.LocalChannel;

import org.apache.commons.cli.ParseException;
import org.testng.Assert;
import org.testng.annotations.Test;

public class ServerInitializerTest {

    @Test
    public void testServerInitializer() throws ParseException {
        ConfigManager.init(ConfigManagerTest.parseArguments(new String[0]));
        FolderScanPluginManager pluginManager =
                new FolderScanPluginManager(ConfigManager.getInstance());

        ServerInitializer initializer =
                new ServerInitializer(null, Connector.ConnectorType.INFERENCE, pluginManager);
        initializer.initChannel(new LocalChannel());

        initializer =
                new ServerInitializer(null, Connector.ConnectorType.MANAGEMENT, pluginManager);
        initializer.initChannel(new LocalChannel());
    }

    @Test
    public void testManagementOriginHandlerInstalled() throws ParseException {
        ConfigManager.init(ConfigManagerTest.parseArguments(new String[0]));
        FolderScanPluginManager pluginManager =
                new FolderScanPluginManager(ConfigManager.getInstance());

        for (Connector.ConnectorType type :
                new Connector.ConnectorType[] {
                    Connector.ConnectorType.MANAGEMENT, Connector.ConnectorType.BOTH
                }) {
            LocalChannel channel = new LocalChannel();
            new ServerInitializer(null, type, pluginManager).initChannel(channel);
            Assert.assertNotNull(
                    channel.pipeline().get("management-origin"),
                    "management-origin handler must be installed on the " + type + " connector");
        }

        LocalChannel inference = new LocalChannel();
        new ServerInitializer(null, Connector.ConnectorType.INFERENCE, pluginManager)
                .initChannel(inference);
        Assert.assertNull(
                inference.pipeline().get("management-origin"),
                "management-origin handler must not be installed on the INFERENCE connector");
    }
}
