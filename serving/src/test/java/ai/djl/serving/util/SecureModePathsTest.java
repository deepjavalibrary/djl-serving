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

import ai.djl.serving.ConfigManagerTest;
import ai.djl.serving.http.IllegalConfigurationException;
import ai.djl.serving.workflow.WorkflowDefinition;
import ai.djl.util.Utils;

import org.apache.commons.cli.ParseException;
import org.mockito.MockedStatic;
import org.mockito.Mockito;
import org.testng.annotations.AfterMethod;
import org.testng.annotations.BeforeMethod;
import org.testng.annotations.Test;

import java.io.IOException;
import java.lang.reflect.Field;
import java.net.URI;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.Paths;
import java.util.List;
import java.util.Properties;

public class SecureModePathsTest {

    private static final Path ROOT = Paths.get("build/mock/plugin-folder");
    private static final Path UNTRUSTED = ROOT.resolve("untrusted");
    private static final Path TRUSTED = ROOT.resolve("trusted");

    @BeforeMethod
    void setUp() throws IOException {
        Utils.deleteQuietly(ROOT);
        Files.createDirectories(UNTRUSTED.resolve("plugins"));
        Files.createDirectories(TRUSTED.resolve("plugins"));
        Files.createDirectories(ROOT.resolve("untrusted2/plugins"));
    }

    @AfterMethod
    void tearDown() {
        Utils.deleteQuietly(ROOT);
    }

    @Test(expectedExceptions = IllegalConfigurationException.class)
    void testPluginFolderInUntrustedChannelRefused() {
        try (MockedStatic<Utils> mocked = mockUtils()) {
            stubEnv(mocked, "true", UNTRUSTED.toString());
            ConfigManager.checkPluginFoldersTrusted(
                    List.of(TRUSTED.resolve("plugins"), UNTRUSTED.resolve("plugins")));
        }
    }

    @Test(expectedExceptions = IllegalConfigurationException.class)
    void testUntrustedChannelInListRefused() {
        String channels = TRUSTED.resolve("other") + ", " + UNTRUSTED.toAbsolutePath();
        try (MockedStatic<Utils> mocked = mockUtils()) {
            stubEnv(mocked, "true", channels);
            ConfigManager.checkPluginFoldersTrusted(List.of(UNTRUSTED.resolve("plugins")));
        }
    }

    @Test(expectedExceptions = IllegalConfigurationException.class)
    void testSymlinkIntoUntrustedChannelRefused() throws IOException {
        Path link = Files.createSymbolicLink(ROOT.resolve("link"), UNTRUSTED.toAbsolutePath());
        try (MockedStatic<Utils> mocked = mockUtils()) {
            stubEnv(mocked, "true", UNTRUSTED.toString());
            ConfigManager.checkPluginFoldersTrusted(List.of(link.resolve("plugins")));
        }
    }

    @Test
    void testTrustedPluginFolderAllowed() {
        try (MockedStatic<Utils> mocked = mockUtils()) {
            stubEnv(mocked, "true", UNTRUSTED.toString());
            // untrusted2 shares a name prefix with untrusted but is a different directory
            ConfigManager.checkPluginFoldersTrusted(
                    List.of(TRUSTED.resolve("plugins"), ROOT.resolve("untrusted2/plugins")));
        }
    }

    @Test
    void testSecureModeOffAllowed() {
        try (MockedStatic<Utils> mocked = mockUtils()) {
            stubEnv(mocked, null, UNTRUSTED.toString());
            ConfigManager.checkPluginFoldersTrusted(List.of(UNTRUSTED.resolve("plugins")));
        }
    }

    @Test(expectedExceptions = IllegalConfigurationException.class)
    void testPluginFolderContainingUntrustedChannelRefused() {
        // the plugin folder is scanned recursively, so a parent of the channel reaches into it
        try (MockedStatic<Utils> mocked = mockUtils()) {
            stubEnv(mocked, "true", UNTRUSTED.toString());
            ConfigManager.checkPluginFoldersTrusted(List.of(ROOT));
        }
    }

    @Test(expectedExceptions = IllegalConfigurationException.class)
    void testGetPluginFolderChecksConfiguredFolder()
            throws IOException, ParseException, ReflectiveOperationException {
        ConfigManager.init(ConfigManagerTest.parseArguments(new String[0]));
        ConfigManager config = ConfigManager.getInstance();
        Properties prop = getProperties(config);
        String previous = prop.getProperty("plugin_folder");
        prop.setProperty("plugin_folder", UNTRUSTED.resolve("plugins").toAbsolutePath().toString());
        try (MockedStatic<Utils> mocked = mockUtils()) {
            stubEnv(mocked, "true", UNTRUSTED.toString());
            config.getPluginFolder();
        } finally {
            if (previous == null) {
                prop.remove("plugin_folder");
            } else {
                prop.setProperty("plugin_folder", previous);
            }
        }
    }

    @Test(expectedExceptions = IllegalConfigurationException.class)
    void testWorkflowInUntrustedChannelRefused() throws IOException {
        Path workflow = UNTRUSTED.resolve("workflow.json");
        Files.write(
                workflow,
                "{\"name\":\"w\",\"models\":{},\"workflow\":{}}".getBytes(StandardCharsets.UTF_8));
        try (MockedStatic<Utils> mocked = mockUtils()) {
            stubEnv(mocked, "true", UNTRUSTED.toString());
            WorkflowDefinition.parse(null, workflow.toUri());
        }
    }

    @Test(expectedExceptions = IllegalConfigurationException.class)
    void testRemoteWorkflowRefused() throws IOException {
        try (MockedStatic<Utils> mocked = mockUtils()) {
            stubEnv(mocked, "true", UNTRUSTED.toString());
            WorkflowDefinition.parse(null, URI.create("https://example.com/workflow.json"));
        }
    }

    @Test
    void testTrustedWorkflowAllowed() {
        try (MockedStatic<Utils> mocked = mockUtils()) {
            stubEnv(mocked, "true", UNTRUSTED.toString());
            ConfigManager.checkWorkflowTrusted(TRUSTED.resolve("workflow.json").toUri());
            ConfigManager.checkWorkflowTrusted(
                    URI.create("jar:" + TRUSTED.resolve("app.jar").toUri() + "!/t.json"));
        }
    }

    @Test(expectedExceptions = IllegalConfigurationException.class)
    void testJarWorkflowInUntrustedChannelRefused() {
        try (MockedStatic<Utils> mocked = mockUtils()) {
            stubEnv(mocked, "true", UNTRUSTED.toString());
            ConfigManager.checkWorkflowTrusted(
                    URI.create("jar:" + UNTRUSTED.resolve("app.jar").toUri() + "!/t.json"));
        }
    }

    private static Properties getProperties(ConfigManager config)
            throws ReflectiveOperationException {
        Field f = ConfigManager.class.getDeclaredField("prop");
        f.setAccessible(true);
        return (Properties) f.get(config);
    }

    private static MockedStatic<Utils> mockUtils() {
        return Mockito.mockStatic(Utils.class, Mockito.CALLS_REAL_METHODS);
    }

    private static void stubEnv(
            MockedStatic<Utils> mocked, String secureMode, String untrustedChannels) {
        mocked.when(() -> Utils.getenv("SAGEMAKER_SECURE_MODE")).thenReturn(secureMode);
        mocked.when(() -> Utils.getenv("SAGEMAKER_UNTRUSTED_CHANNELS"))
                .thenReturn(untrustedChannels);
    }
}
